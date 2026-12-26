"""Live numbers from the prediction log: accuracy once outcomes arrive, and what inputs look like now."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from los import db
from los.config import FamilyConfig


def joined(family: str, since=None) -> pd.DataFrame:
    """Predictions joined to their outcomes (only those that have one)."""
    with db.session() as s:
        q = (s.query(db.Prediction, db.Outcome).join(db.Outcome, db.Outcome.prediction_id == db.Prediction.id)
             .filter(db.Prediction.family == family))
        if since is not None:
            q = q.filter(db.Prediction.created_at >= since)
        rows = [{"prediction_id": p.id, "model_version": p.model_version, "created_at": p.created_at,
                 "predicted_days": p.predicted_days, "low": p.low, "high": p.high, "bucket": p.bucket,
                 "actual_days": o.actual_days} for p, o in q.all()]
    return pd.DataFrame(rows)


def live_accuracy(cfg: FamilyConfig, days: float | None = None, now=None) -> dict:
    now = now or db.now()
    since = None if days is None else now - timedelta(days=days)
    df = joined(cfg.family, since)
    if df.empty:
        return {"rows": 0}
    err = (df["predicted_days"] - df["actual_days"]).abs()
    out = {"rows": int(len(df)), "mae": float(err.mean()),
           "coverage": float(((df["actual_days"] >= df["low"]) & (df["actual_days"] <= df["high"])).mean()),
           "by_version": {int(v): {"rows": int(len(g)), "mae": float((g["predicted_days"] - g["actual_days"]).abs().mean())}
                          for v, g in df.groupby("model_version")}}
    week = pd.to_datetime(df["created_at"], utc=True).dt.tz_localize(None).dt.to_period("W").astype(str)
    out["by_week"] = {w: {"rows": int(len(g)), "mae": float((g["predicted_days"] - g["actual_days"]).abs().mean())}
                      for w, g in df.groupby(week)}
    return out


def recent_inputs(family: str, days: float | None = None, limit: int = 50_000, version: int | None = None, now=None) -> pd.DataFrame:
    """Inputs of recent prediction requests, for drift checks. Returns (frame, predicted days)."""
    now = now or db.now()
    with db.session() as s:
        q = s.query(db.Prediction).filter(db.Prediction.family == family)
        if days is not None:
            q = q.filter(db.Prediction.created_at >= now - timedelta(days=days))
        if version is not None:
            q = q.filter(db.Prediction.model_version == version)
        rows = q.order_by(db.Prediction.id.desc()).limit(limit).all()
        data = [{**(r.inputs or {}), "__predicted_days": r.predicted_days} for r in rows]
    return pd.DataFrame(data)


def prediction_psi(profile: dict, predicted_days: np.ndarray) -> float:
    """How far live predictions have moved from the spread the model showed at training time."""
    from los.monitoring.drift import psi

    if not profile or not profile.get("edges") or len(predicted_days) == 0:
        return 0.0
    idx = np.searchsorted(np.asarray(profile["edges"]), np.asarray(predicted_days, dtype="float64"), side="right")
    actual = np.bincount(idx, minlength=len(profile["edges"]) + 1) / len(predicted_days)
    return psi(np.asarray(profile["shares"]), actual)
