"""Paths and connection strings. Everything is overridable by environment variables."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _root() -> Path:
    env = os.environ.get("LOS_HOME")
    if env:
        return Path(env).resolve()
    # src/los/settings.py -> project root is two levels above the package
    return Path(__file__).resolve().parents[2]


ROOT = _root()
DATA_DIR = Path(os.environ.get("LOS_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
INCOMING_DIR = DATA_DIR / "incoming"
QUARANTINE_DIR = DATA_DIR / "quarantine"
REPORTS_DIR = Path(os.environ.get("LOS_REPORTS_DIR", ROOT / "reports"))
CONFIG_DIR = Path(os.environ.get("LOS_CONFIG_DIR", ROOT / "configs"))
ARTIFACT_DIR = Path(os.environ.get("LOS_ARTIFACT_DIR", ROOT / "mlartifacts"))

DATABASE_URL = os.environ.get("LOS_DATABASE_URL", f"sqlite:///{ROOT / 'los.db'}")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")

# How often the API looks for a new champion, in seconds.
MODEL_POLL_SECONDS = float(os.environ.get("LOS_MODEL_POLL_SECONDS", "30"))
# How often the worker wakes up, in seconds.
WORKER_INTERVAL_SECONDS = float(os.environ.get("LOS_WORKER_INTERVAL_SECONDS", "60"))


def ensure_dirs() -> None:
    for d in (RAW_DIR, PARQUET_DIR, INCOMING_DIR, QUARANTINE_DIR, REPORTS_DIR, ARTIFACT_DIR):
        d.mkdir(parents=True, exist_ok=True)
