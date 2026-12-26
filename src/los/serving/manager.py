"""Holds the champion model of every family in memory and swaps it without a restart.

A background thread asks the registry which version is the champion. When the answer changes,
the new bundle is loaded and warmed up beside the old one, and only then does the reference
switch. A request that is already running keeps the model object it started with, so nothing is
dropped. If the new bundle cannot be loaded, the old one keeps serving.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import pandas as pd

from los import settings
from los.config import get_config, list_families
from los.models.bundle import LOSModel
from los.registry import registry


@dataclass
class Loaded:
    version: int
    model: LOSModel
    loaded_at: float = field(default_factory=time.time)


class ModelManager:
    def __init__(self, families: list[str] | None = None, poll_seconds: float | None = None):
        self.families = families or [f for f in list_families() if get_config(f).servable]
        self.poll_seconds = settings.MODEL_POLL_SECONDS if poll_seconds is None else poll_seconds
        self._current: dict[str, Loaded] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: dict[str, str] = {}
        self.swaps: list[dict] = []

    def get(self, family: str) -> Loaded | None:
        return self._current.get(family)  # reading a dict entry is atomic

    def _warm_up(self, model: LOSModel) -> None:
        """One throwaway prediction, so the first real request is not the slow one."""
        row = {c: None for c in model.input_columns}
        model.predict(pd.DataFrame([row]))

    def refresh(self, family: str) -> bool:
        """Load the champion if it changed. Returns True when a swap happened."""
        try:
            version = registry.get_alias(family, "champion")
            current = self._current.get(family)
            if version is None or (current is not None and current.version == version):
                return False
            model = registry.load_bundle(family, version)
            self._warm_up(model)
            with self._lock:
                self._current[family] = Loaded(version, model)
            self.swaps.append({"family": family, "from": current.version if current else None, "to": version, "at": time.time()})
            self.last_error.pop(family, None)
            return True
        except Exception as e:  # keep serving what we have
            self.last_error[family] = repr(e)
            return False

    def refresh_all(self) -> None:
        for family in self.families:
            self.refresh(family)

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            self.refresh_all()

    def start(self) -> None:
        self.refresh_all()
        self._thread = threading.Thread(target=self._loop, name="model-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
