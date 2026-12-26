"""What starts a retrain. Each rule returns a short reason, or nothing."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from los import db
from los.config import FamilyConfig
from los.data import store
from los.monitoring import drift as drift_mod
from los.monitoring import live
from los.registry import registry


def pending_requests(family: str) -> list[int]:
    with db.session() as s:
        return [r.id for r in s.query(db.RetrainRequest).filter_by(family=family, status="pending").all()]


def close_requests(ids: list[int]) -> None:
    if not ids:
        return
    with db.session() as s:
        s.query(db.RetrainRequest).filter(db.RetrainRequest.id.in_(ids)).update({"status": "done"}, synchronize_session=False)


def check(cfg: FamilyConfig, now: datetime | None = None, as_of: int | None = None) -> list[str]:
    """Every reason to retrain right now. An empty list means: leave the champion alone."""
    now = now or datetime.now(timezone.utc)
    t = cfg.triggers
    periods = [p for p in store.list_periods(cfg.family) if as_of is None or p <= as_of]
    if not periods:
        return []
    reasons: list[str] = []
    version = registry.get_alias(cfg.family, "champion")
    if version is None:
        return ["bootstrap: no champion yet"]
    champion = registry.load_bundle(cfg.family, version)
    meta = champion.meta

    if pending_requests(cfg.family):
        reasons.append("manual request")

    # new data: periods the champion has never seen
    new_periods = [p for p in periods if p > int(meta.get("as_of", -1))]
    new_rows = sum(store.row_count(cfg.family, p) for p in new_periods)
    trained_rows = max(1, int(meta.get("counts", {}).get("rows_available", 1)))
    if new_rows >= int(t["min_new_rows"]) or (new_rows > 0 and new_rows / trained_rows >= float(t["min_new_fraction"])):
        reasons.append(f"new data: {new_rows:,} rows in period(s) {new_periods}")

    # schedule: the champion is old
    trained_at = datetime.fromisoformat(meta["trained_at"])
    age_days = (now - trained_at).total_seconds() / 86400
    if age_days >= float(t["max_age_days"]):
        reasons.append(f"schedule: champion is {age_days:.0f} days old")

    # drift: recent requests look different from the training data
    recent = live.recent_inputs(cfg.family, days=float(t["accuracy_window_days"]), now=now)
    if len(recent) >= int(t["accuracy_min_rows"]):
        cols = [c for c in champion.input_columns if c in recent.columns]
        if len(cols) == len(champion.input_columns):
            d = drift_mod.drift(champion, recent, top=int(t["psi_top_features"]))
            if d["max_psi"] > float(t["psi_threshold"]):
                reasons.append(f"drift: PSI {d['max_psi']:.2f} on {d['worst_feature']}")

    # accuracy drop: live error is clearly worse than what the gate measured
    acc = live.live_accuracy(cfg, days=float(t["accuracy_window_days"]), now=now)
    by_v = acc.get("by_version", {}).get(version)
    gate_mae = _gate_time_mae(cfg.family, version)
    if by_v and by_v["rows"] >= int(t["accuracy_min_rows"]) and gate_mae:
        if by_v["mae"] > gate_mae * (1 + float(t["accuracy_drop"])):
            reasons.append(f"accuracy drop: live MAE {by_v['mae']:.3f} against {gate_mae:.3f} at gate time")
    return reasons


def _gate_time_mae(family: str, version: int) -> float | None:
    with db.session() as s:
        run = (s.query(db.TrainingRun).filter_by(family=family, model_version=version)
               .order_by(db.TrainingRun.id.desc()).first())
        if run is None or not run.metrics:
            return None
        return (run.metrics.get("fresh") or {}).get("mae")
