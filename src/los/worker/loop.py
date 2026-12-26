"""The worker: a separate process that keeps the models fresh.

Every cycle, for each family:
1. take in new data (files in the incoming folder, matured outcomes from the API)
2. watch a freshly published champion and roll it back if it misbehaves
3. check the triggers
4. if one fired: train a challenger, run the gate, publish or reject

The API never waits for any of this. It only sees the champion alias move.
"""
from __future__ import annotations

import time
import traceback
from datetime import datetime, timedelta, timezone

from los import db, pipeline, settings
from los.config import FamilyConfig, get_config, list_families
from los.data import store
from los.monitoring import live
from los.registry import registry
from los.worker import ingest, triggers

WATCH_HOURS = 6.0          # how long a new champion is watched
WATCH_MIN_ROWS = 200       # predictions needed before judging it
WATCH_MAX_PSI = 0.5        # live predictions this far from the training spread: roll back
WATCH_MAX_ERRORS = 5       # this many failed predictions: roll back


def watch_new_champion(cfg: FamilyConfig, now: datetime | None = None, log=print) -> dict | None:
    """Automatic rollback: if the newly published champion errors or predicts abnormally, go back."""
    now = now or datetime.now(timezone.utc)
    with db.session() as s:
        last = s.query(db.Promotion).filter_by(family=cfg.family).order_by(db.Promotion.id.desc()).first()
        if last is None or last.mode not in ("auto", "manual") or last.from_version is None:
            return None
        at = last.at if last.at.tzinfo else last.at.replace(tzinfo=timezone.utc)
        if now - at > timedelta(hours=WATCH_HOURS):
            return None
        version = last.to_version
        errors = s.query(db.ModelError).filter(db.ModelError.family == cfg.family, db.ModelError.model_version == version,
                                               db.ModelError.at >= at).count()
    if registry.get_alias(cfg.family, "champion") != version:
        return None
    reason = None
    if errors >= WATCH_MAX_ERRORS:
        reason = f"{errors} failed predictions since v{version} was published"
    else:
        recent = live.recent_inputs(cfg.family, version=version, now=now)
        if len(recent) >= WATCH_MIN_ROWS:
            model = registry.load_bundle(cfg.family, version)
            p = live.prediction_psi(model.meta.get("prediction_profile", {}), recent["__predicted_days"].to_numpy())
            if p > WATCH_MAX_PSI:
                reason = f"live predictions of v{version} moved abnormally (PSI {p:.2f})"
    if reason:
        res = registry.rollback(cfg.family, mode="auto_rollback", reason=reason)
        log(f"{cfg.family}: AUTO ROLLBACK to v{res['to']}: {reason}")
        return {"rolled_back": True, "reason": reason, **res}
    return {"rolled_back": False}


def run_cycle(family: str, now: datetime | None = None, log=print) -> dict:
    cfg = get_config(family)
    out: dict = {"family": family, "ingested": [], "outcomes": None, "watch": None, "reasons": [], "retrain": None}
    out["ingested"] = ingest.ingest_files(cfg, log=log)
    out["outcomes"] = ingest.export_outcomes(cfg, now=now, log=log)
    out["watch"] = watch_new_champion(cfg, now=now, log=log)
    if not store.list_periods(family):
        return out
    request_ids = triggers.pending_requests(family)
    out["reasons"] = triggers.check(cfg, now=now)
    if out["reasons"]:
        log(f"{family}: retrain triggered: {'; '.join(out['reasons'])}")
        result = pipeline.retrain(family, trigger="; ".join(out["reasons"])[:200], log=log)
        triggers.close_requests(request_ids)
        out["retrain"] = {"status": result.status, "version": result.version, "summary": result.summary()}
    return out


def run_forever(families: list[str] | None = None, interval: float | None = None, log=print) -> None:
    interval = settings.WORKER_INTERVAL_SECONDS if interval is None else interval
    settings.ensure_dirs()
    db.get_engine()
    log(f"worker started: families={families or 'all servable'}, every {interval:.0f}s")
    while True:
        for family in (families or [f for f in list_families() if get_config(f).servable]):
            try:
                run_cycle(family, log=log)
            except Exception as e:  # one family failing must not stop the others
                log(f"{family}: cycle failed: {e!r}\n{traceback.format_exc()[-800:]}")
        try:
            from los.monitoring import reports
            reports.write_status_page()
        except Exception as e:
            log(f"status page not written: {e!r}")
        time.sleep(interval)
