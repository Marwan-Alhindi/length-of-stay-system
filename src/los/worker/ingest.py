"""How new data enters the store.

1. Files dropped in data/incoming/<family>/ (CSV or Parquet, in the family's canonical columns).
2. Outcomes reported to the API: a prediction plus the actual stay at discharge is a new labelled row.

Either way the batch is validated first. A bad batch is moved to data/quarantine/<family>/ with the reason.
"""
from __future__ import annotations

import shutil
from datetime import timedelta

import numpy as np
import pandas as pd

from los import db, settings
from los.config import FamilyConfig
from los.data import store
from los.data.validation import BatchRejected, validate_batch


def _next_period(cfg: FamilyConfig, df: pd.DataFrame | None = None) -> int:
    periods = store.list_periods(cfg.family)
    if cfg.period_kind == "year" and df is not None and cfg.period_col in df.columns:
        years = pd.to_numeric(df[cfg.period_col], errors="coerce").dropna().unique()
        if len(years) != 1:
            raise BatchRejected(f"a batch must hold exactly one {cfg.period_col}, found {sorted(years)[:5]}")
        year = int(years[0])
        if year in periods:
            raise BatchRejected(f"period {year} is already in the store")
        return year
    return (max(periods) + 1) if periods else 0


def _with_ids(df: pd.DataFrame, cfg: FamilyConfig, period: int) -> pd.DataFrame:
    if cfg.id_col not in df.columns:
        df = df.copy()
        df[cfg.id_col] = period * 10_000_000 + np.arange(len(df), dtype=np.int64)
    return df


def ingest_files(cfg: FamilyConfig, log=print) -> list[dict]:
    """Validate and store every file waiting in the incoming folder. Returns one record per file."""
    folder = settings.INCOMING_DIR / cfg.family
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".csv", ".parquet")):
        try:
            df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
            period = _next_period(cfg, df)
            clean = validate_batch(df.drop(columns=[cfg.period_col], errors="ignore"), cfg)
            clean = _with_ids(clean, cfg, period)
            store.write_period(cfg.family, period, clean)
            archive = settings.RAW_DIR / "ingested" / cfg.family
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), archive / f"period={period}__{path.name}")
            rec = {"file": path.name, "status": "accepted", "period": period, "rows": int(len(clean)), "detail": ""}
            log(f"  ingest {cfg.family}: accepted {path.name} as period {period} ({len(clean):,} rows)")
        except Exception as e:
            reason = str(e) if isinstance(e, BatchRejected) else repr(e)
            qdir = settings.QUARANTINE_DIR / cfg.family
            qdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), qdir / path.name)
            (qdir / f"{path.name}.reason.txt").write_text(reason)
            rec = {"file": path.name, "status": "quarantined", "period": None, "rows": 0, "detail": reason}
            log(f"  ingest {cfg.family}: QUARANTINED {path.name}: {reason[:300]}")
        with db.session() as s:
            s.add(db.IngestedBatch(family=cfg.family, source=rec["file"], period=rec["period"], rows=rec["rows"],
                                   status=rec["status"], detail=rec["detail"][:4000]))
        results.append(rec)
    return results


def matured_rows(cfg: FamilyConfig, now=None) -> pd.DataFrame:
    """Logged predictions old enough to train on, not exported yet.

    A stay is "mature" once the admission is older than the maturity window. Mature stays with a
    reported outcome become labelled rows. Mature stays with no outcome are patients still in
    hospital: they enter with their stay so far and censored = 1 ("at least this long").
    """
    now = now or db.now()
    cutoff = now - timedelta(days=cfg.maturity_days)
    with db.session() as s:
        q = (s.query(db.Prediction, db.Outcome)
             .outerjoin(db.Outcome, db.Outcome.prediction_id == db.Prediction.id)
             .filter(db.Prediction.family == cfg.family, db.Prediction.used_in_batch.is_(None),
                     db.Prediction.admitted_at <= cutoff))
        rows = []
        for pred, out in q.all():
            admitted = pred.admitted_at if pred.admitted_at.tzinfo else pred.admitted_at.replace(tzinfo=now.tzinfo)
            if out is not None:
                los, censored = float(out.actual_days), 0
            else:
                los, censored = min(cfg.target_cap, (now - admitted).total_seconds() / 86400.0), 1
            rows.append({**(pred.inputs or {}), cfg.target: los, "censored": censored, "prediction_id": pred.id})
    return pd.DataFrame(rows)


def export_outcomes(cfg: FamilyConfig, now=None, min_rows: int | None = None, log=print) -> dict | None:
    """Turn matured predictions into a new stored period, once there are enough of them."""
    df = matured_rows(cfg, now)
    need = int(cfg.triggers["min_new_rows"]) if min_rows is None else min_rows
    if len(df) < max(1, need):
        return None
    ids = df.pop("prediction_id").astype("int64").tolist()
    period = _next_period(cfg)
    try:
        clean = validate_batch(df, cfg)
    except BatchRejected as e:
        with db.session() as s:
            s.add(db.IngestedBatch(family=cfg.family, source="outcomes", period=None, rows=0, status="quarantined",
                                   detail=str(e)[:4000]))
        log(f"  outcomes {cfg.family}: batch rejected: {str(e)[:300]}")
        return {"status": "quarantined", "detail": str(e)}
    clean["censored"] = df["censored"].to_numpy(dtype="float32")
    clean = _with_ids(clean, cfg, period)
    store.write_period(cfg.family, period, clean)
    with db.session() as s:
        s.query(db.Prediction).filter(db.Prediction.id.in_(ids)).update({"used_in_batch": period}, synchronize_session=False)
        s.add(db.IngestedBatch(family=cfg.family, source="outcomes", period=period, rows=int(len(clean)), status="accepted"))
    log(f"  outcomes {cfg.family}: {len(clean):,} matured rows stored as period {period} "
        f"({int(clean['censored'].sum())} still in hospital)")
    return {"status": "accepted", "period": period, "rows": int(len(clean))}
