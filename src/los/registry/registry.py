"""The model registry, on top of MLflow.

Every trained bundle becomes a numbered version of the registered model "los-<family>".
Three aliases point at versions:

champion    what production serves
previous    the champion before that, kept for instant rollback
challenger  the newest version that has not been decided yet

Publishing a model is nothing more than moving the champion alias.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.parse import urlparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from los import db, settings
from los.models.bundle import LOSModel

BUNDLE_NAME = "bundle.joblib"
_lock = threading.Lock()


def client() -> MlflowClient:
    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)


def model_name(family: str) -> str:
    return f"los-{family}"


def experiment_id(family: str) -> str:
    c = client()
    name = f"los-{family}"
    exp = c.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    if urlparse(settings.MLFLOW_TRACKING_URI).scheme in ("http", "https"):
        return c.create_experiment(name)  # the tracking server decides where artifacts live
    location = (settings.ARTIFACT_DIR / family).resolve()
    location.mkdir(parents=True, exist_ok=True)
    return c.create_experiment(name, artifact_location=location.as_uri())


def register(family: str, bundle_path: Path, params: dict, metrics: dict[str, float], tags: dict[str, str],
             extra_files: dict[str, str] | None = None) -> tuple[int, str]:
    """Logs one training run with its bundle and creates a new model version. Returns (version, run id)."""
    c = client()
    name = model_name(family)
    try:
        c.create_registered_model(name)
    except MlflowException:
        pass  # already exists
    run = c.create_run(experiment_id(family), tags={"family": family, **{k: str(v)[:250] for k, v in tags.items()}})
    run_id = run.info.run_id
    try:
        for k, v in params.items():
            c.log_param(run_id, k, str(v)[:480])
        for k, v in metrics.items():
            c.log_metric(run_id, k, float(v))
        c.log_artifact(run_id, str(bundle_path), artifact_path="model")
        for fname, text in (extra_files or {}).items():
            c.log_text(run_id, text, f"reports/{fname}")
        c.set_terminated(run_id, "FINISHED")
    except Exception:
        c.set_terminated(run_id, "FAILED")
        raise
    source = f"{c.get_run(run_id).info.artifact_uri}/model"
    mv = c.create_model_version(name, source=source, run_id=run_id,
                                tags={"state": "challenger", **{k: str(v)[:250] for k, v in tags.items()}})
    c.set_registered_model_alias(name, "challenger", mv.version)
    return int(mv.version), run_id


def get_alias(family: str, alias: str) -> int | None:
    try:
        return int(client().get_model_version_by_alias(model_name(family), alias).version)
    except MlflowException:
        return None


def version_info(family: str, version: int) -> dict:
    mv = client().get_model_version(model_name(family), str(version))
    return {"version": int(mv.version), "run_id": mv.run_id, "tags": dict(mv.tags or {}),
            "created": mv.creation_timestamp, "aliases": list(getattr(mv, "aliases", []) or [])}


def list_versions(family: str) -> list[dict]:
    try:
        versions = client().search_model_versions(f"name='{model_name(family)}'")
    except MlflowException:
        return []
    out = [{"version": int(v.version), "run_id": v.run_id, "tags": dict(v.tags or {}),
            "created": v.creation_timestamp, "aliases": list(getattr(v, "aliases", []) or [])} for v in versions]
    return sorted(out, key=lambda v: v["version"])


def set_state(family: str, version: int, state: str) -> None:
    client().set_model_version_tag(model_name(family), str(version), "state", state)


_cache: dict[tuple[str, int], LOSModel] = {}


def load_bundle(family: str, version: int, use_cache: bool = True) -> LOSModel:
    key = (family, int(version))
    if use_cache and key in _cache:
        return _cache[key]
    mv = client().get_model_version(model_name(family), str(version))
    local = mlflow.artifacts.download_artifacts(artifact_uri=f"{mv.source}/{BUNDLE_NAME}",
                                                tracking_uri=settings.MLFLOW_TRACKING_URI)
    model = LOSModel.load(Path(local))
    model.meta["version"] = int(version)
    if use_cache:
        _cache[key] = model
        for old in sorted(k for k in _cache if k[0] == family)[:-4]:  # keep the last few in memory
            _cache.pop(old, None)
    return model


def promote(family: str, version: int, mode: str, reason: str = "") -> dict:
    """Make `version` the champion. The old champion becomes `previous`."""
    with _lock:
        c = client()
        name = model_name(family)
        old = get_alias(family, "champion")
        if old == int(version):
            return {"family": family, "from": old, "to": int(version), "changed": False}
        older = get_alias(family, "previous")
        c.set_registered_model_alias(name, "champion", str(version))
        set_state(family, int(version), "champion")
        if old is not None:
            c.set_registered_model_alias(name, "previous", str(old))
            set_state(family, old, "previous")
        if older is not None and older not in (old, int(version)):
            set_state(family, older, "archived")
        if get_alias(family, "challenger") == int(version):
            c.delete_registered_model_alias(name, "challenger")
        with db.session() as s:
            s.add(db.Promotion(family=family, from_version=old, to_version=int(version), mode=mode, reason=reason[:2000]))
        return {"family": family, "from": old, "to": int(version), "changed": True}


def reject(family: str, version: int) -> None:
    set_state(family, int(version), "rejected")
    if get_alias(family, "challenger") == int(version):
        client().delete_registered_model_alias(model_name(family), "challenger")


def rollback(family: str, mode: str = "rollback", reason: str = "") -> dict:
    """Swap champion and previous."""
    with _lock:
        c = client()
        name = model_name(family)
        champ, prev = get_alias(family, "champion"), get_alias(family, "previous")
        if prev is None:
            raise RuntimeError(f"{family}: there is no previous version to roll back to")
        c.set_registered_model_alias(name, "champion", str(prev))
        set_state(family, prev, "champion")
        if champ is not None:
            c.set_registered_model_alias(name, "previous", str(champ))
            set_state(family, champ, "previous" if mode == "rollback" else "rolled_back")
        with db.session() as s:
            s.add(db.Promotion(family=family, from_version=champ, to_version=prev, mode=mode, reason=reason[:2000]))
        return {"family": family, "from": champ, "to": prev, "changed": True}


def status(family: str) -> dict:
    out = {"family": family, "champion": get_alias(family, "champion"), "previous": get_alias(family, "previous"),
           "challenger": get_alias(family, "challenger")}
    return out


def run_metrics(run_id: str) -> dict:
    return dict(client().get_run(run_id).data.metrics)


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, default=str)
