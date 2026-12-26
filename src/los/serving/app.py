"""The HTTP API. Run with:  los serve   (or: uvicorn los.serving.app:app)

It only ever reads the champion from the registry. Training happens in the worker process.
"""
from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from los import db, pipeline, settings
from los.config import get_config
from los.models.bundle import LOSModel
from los.registry import registry
from los.serving.manager import Loaded, ModelManager

manager: ModelManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    settings.ensure_dirs()
    db.get_engine()
    manager = ModelManager()
    manager.start()
    yield
    manager.stop()


app = FastAPI(title="Length of stay API", version="0.1.0", lifespan=lifespan)
settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(settings.REPORTS_DIR), html=True), name="reports")


# ------------------------------------------------------------------ request and response shapes
class PredictItem(BaseModel):
    patient: dict[str, Any] = Field(description="The input fields of the family, by name")
    encounter_id: str | None = Field(default=None, description="Your own id for this stay, to report the outcome later")
    admitted_at: datetime | None = Field(default=None, description="Admission time. Defaults to now")


class BatchRequest(BaseModel):
    items: list[PredictItem] = Field(max_length=5000)


class Prediction(BaseModel):
    prediction_id: int | None
    family: str
    model_version: int
    predicted_days: float
    low: float
    high: float
    bucket: str
    bucket_probabilities: dict[str, float]
    long_stay: bool
    p_long_stay: float
    warnings: list[str] = []


class OutcomeRequest(BaseModel):
    prediction_id: int | None = None
    encounter_id: str | None = None
    actual_days: float = Field(ge=0)
    discharged_at: datetime | None = None


class AdminRequest(BaseModel):
    family: str
    reason: str = "manual"
    version: int | None = None


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Admin calls need the token when LOS_ADMIN_TOKEN is set. With no token configured they are open (sandbox)."""
    expected = os.environ.get("LOS_ADMIN_TOKEN")
    if expected and x_admin_token != expected:
        raise HTTPException(status_code=401, detail="admin token required")


# ------------------------------------------------------------------ validation
def validate_record(model: LOSModel, record: dict[str, Any], forbidden: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Check one input record against the schema of the model that will score it.

    Bad input is refused with every problem listed. Nothing is silently filled in.
    """
    schema = model.meta["input_schema"]
    cats, nums = schema["categorical"], schema["numeric"]
    optional, strict, bounds = set(schema["optional"]), schema["strict_categories"], schema["numeric_bounds"]
    problems, warnings, clean = [], [], {}
    for key in record:
        if key in forbidden:
            problems.append(f"{key}: not known at admission, so it is not accepted as an input")
        elif key not in cats and key not in nums:
            problems.append(f"{key}: unknown field")
    for c in nums:
        v = record.get(c)
        if v is None or (isinstance(v, str) and not v.strip()):
            if c not in optional:
                problems.append(f"{c}: required")
            clean[c] = None
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            problems.append(f"{c}: must be a number, got {v!r}")
            continue
        if math.isnan(f) or math.isinf(f):
            problems.append(f"{c}: must be a finite number")
            continue
        if c in bounds and not (bounds[c][0] <= f <= bounds[c][1]):
            problems.append(f"{c}: {f} is outside the allowed range {bounds[c][0]} to {bounds[c][1]}")
            continue
        clean[c] = f
    known = model.preprocessor.categories_
    for c in cats:
        v = record.get(c)
        if v is None or (isinstance(v, str) and not v.strip()):
            if c not in optional:
                problems.append(f"{c}: required")
            clean[c] = None
            continue
        text = str(v).strip()
        if c in strict and text not in strict[c]:
            problems.append(f"{c}: {text!r} is not one of {strict[c]}")
            continue
        if text not in known.get(c, []):
            warnings.append(f"{c}: value {text!r} was never seen in training and is treated as unknown")
        clean[c] = text
    if problems:
        raise HTTPException(status_code=422, detail={"message": "invalid input", "problems": problems})
    return clean, warnings


def get_loaded(family: str) -> Loaded:
    try:
        cfg = get_config(family)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown family {family!r}")
    if not cfg.servable:
        raise HTTPException(status_code=404, detail=f"family {family!r} is not served")
    loaded = manager.get(family) if manager else None
    if loaded is None:
        raise HTTPException(status_code=503, detail=f"no published model for {family!r} yet")
    return loaded


def score(family: str, loaded: Loaded, items: list[PredictItem], records: list[dict], warnings: list[list[str]],
          save: bool = True) -> list[Prediction]:
    try:
        out = loaded.model.predict(pd.DataFrame(records))
    except Exception as e:
        with db.session() as s:
            s.add(db.ModelError(family=family, model_version=loaded.version, error=repr(e)[:2000]))
        raise HTTPException(status_code=500, detail=f"the model failed on this input: {e!r}")
    labels = loaded.model.decision.labels
    now = db.now()
    rows = []
    for i, item in enumerate(items):
        r = out.iloc[i]
        rows.append(db.Prediction(family=family, model_version=loaded.version, encounter_id=item.encounter_id,
                                  inputs=records[i], predicted_days=float(r["predicted_days"]), low=float(r["low"]),
                                  high=float(r["high"]), bucket=str(r["bucket"]), p_long_stay=float(r["p_long_stay"]),
                                  admitted_at=item.admitted_at or now))
    if save:
        with db.session() as s:
            s.add_all(rows)
            s.flush()
            ids = [row.id for row in rows]
    else:
        ids = [None] * len(rows)
    result = []
    for i in range(len(items)):
        r = out.iloc[i]
        result.append(Prediction(
            prediction_id=ids[i], family=family, model_version=loaded.version,
            predicted_days=round(float(r["predicted_days"]), 3), low=round(float(r["low"]), 3), high=round(float(r["high"]), 3),
            bucket=str(r["bucket"]), bucket_probabilities={labels[k]: round(float(r[f"p_{k}"]), 4) for k in range(len(labels))},
            long_stay=bool(r["long_stay"]), p_long_stay=round(float(r["p_long_stay"]), 4), warnings=warnings[i]))
    return result


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    loaded = {f: manager.get(f).version for f in manager.families if manager.get(f)} if manager else {}
    waiting = [f for f in (manager.families if manager else []) if f not in loaded]
    return {"status": "ok" if loaded else "no model loaded", "models": loaded, "no_model_yet": waiting,
            "load_errors": manager.last_error if manager else {}}


@app.get("/models")
def models():
    out = []
    for family in (manager.families if manager else []):
        st = registry.status(family)
        loaded = manager.get(family)
        entry = {**st, "serving_version": loaded.version if loaded else None}
        if loaded:
            meta = loaded.model.meta
            entry.update({"trained_at": meta.get("trained_at"), "as_of_period": meta.get("as_of"),
                          "model_kind": meta.get("model_kind"), "feature_set": meta.get("feature_set"),
                          "inputs": meta.get("input_schema")})
            try:
                run_id = registry.version_info(family, loaded.version)["run_id"]
                m = registry.run_metrics(run_id)
                entry["metrics"] = {k: round(v, 4) for k, v in m.items() if k.startswith("fresh_")}
            except Exception:
                entry["metrics"] = {}
        out.append(entry)
    return {"families": out}


@app.post("/predict/{family}", response_model=Prediction)
def predict(family: str, item: PredictItem):
    loaded = get_loaded(family)
    record, warnings = validate_record(loaded.model, item.patient, get_config(family).forbidden_columns)
    return score(family, loaded, [item], [record], [warnings])[0]


@app.post("/predict/{family}/batch")
def predict_batch(family: str, body: BatchRequest):
    """Many patients in one call. A bad row gets its own error and does not block the others."""
    loaded = get_loaded(family)
    forbidden = get_config(family).forbidden_columns
    good_items, good_records, good_warnings, positions, results = [], [], [], [], [None] * len(body.items)
    for i, item in enumerate(body.items):
        try:
            record, warnings = validate_record(loaded.model, item.patient, forbidden)
            good_items.append(item); good_records.append(record); good_warnings.append(warnings); positions.append(i)
        except HTTPException as e:
            results[i] = {"success": False, "error": e.detail}
    if good_items:
        for pos, pred in zip(positions, score(family, loaded, good_items, good_records, good_warnings)):
            results[pos] = {"success": True, **pred.model_dump()}
    return {"family": family, "model_version": loaded.version, "count": len(results),
            "failed": sum(1 for r in results if not r["success"]), "results": results}


@app.post("/outcomes")
def outcomes(body: OutcomeRequest):
    """Report the actual stay at discharge. This is how new training data is born."""
    if body.prediction_id is None and not body.encounter_id:
        raise HTTPException(status_code=422, detail="give prediction_id or encounter_id")
    with db.session() as s:
        q = s.query(db.Prediction)
        pred = (q.filter_by(id=body.prediction_id).first() if body.prediction_id is not None
                else q.filter_by(encounter_id=body.encounter_id).order_by(db.Prediction.id.desc()).first())
        if pred is None:
            raise HTTPException(status_code=404, detail="no such prediction")
        if s.query(db.Outcome).filter_by(prediction_id=pred.id).first() is not None:
            raise HTTPException(status_code=409, detail="an outcome is already recorded for this prediction")
        s.add(db.Outcome(prediction_id=pred.id, actual_days=body.actual_days, discharged_at=body.discharged_at or db.now()))
        return {"prediction_id": pred.id, "family": pred.family, "predicted_days": pred.predicted_days,
                "actual_days": body.actual_days, "error_days": round(pred.predicted_days - body.actual_days, 3)}


@app.post("/admin/retrain", dependencies=[Depends(require_admin)])
def admin_retrain(body: AdminRequest):
    """Ask the worker to retrain. Returns at once: the training runs in the worker, not here."""
    get_config(body.family)
    with db.session() as s:
        req = db.RetrainRequest(family=body.family, reason=body.reason[:200])
        s.add(req)
        s.flush()
        return {"queued": True, "request_id": req.id, "note": "the worker picks this up on its next cycle"}


@app.post("/admin/rollback", dependencies=[Depends(require_admin)])
def admin_rollback(body: AdminRequest):
    try:
        res = registry.rollback(body.family, mode="rollback", reason=body.reason)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    manager.refresh(body.family)
    return res


@app.post("/admin/approve", dependencies=[Depends(require_admin)])
def admin_approve(body: AdminRequest):
    """Publish a challenger that passed the gate while auto_promote was off."""
    version = body.version or registry.get_alias(body.family, "challenger")
    if version is None:
        raise HTTPException(status_code=409, detail="no challenger is waiting")
    with db.session() as s:
        run = s.query(db.TrainingRun).filter_by(family=body.family, model_version=version).order_by(db.TrainingRun.id.desc()).first()
        if run is None or run.status != "waiting_approval":
            raise HTTPException(status_code=409, detail=f"v{version} is not waiting for approval (it must pass the gate first)")
    res = pipeline.approve(body.family, version, body.reason)
    manager.refresh(body.family)
    return res


# ------------------------------------------------------------------ Healora-compatible endpoint
HEALORA_ALIASES = {"dialysisrenalendstage": "dialysis", "psychologicaldisordermajor": "psychdisorder",
                   "bun": "bloodureanitro", "secondary_diagnosis_count": "secondarydiagnosisnonicd9"}
HEALORA_FLAGS = ["dialysis", "asthma", "irondef", "pneum", "substancedependence", "psychdisorder", "depress",
                 "psychother", "fibrosisandother", "malnutrition", "hemo"]


def _parse_admission(value: Any) -> datetime:
    text = str(value or "").strip().replace("Z", "")
    if not text:
        return datetime.now()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            parsed = datetime.strptime(text, fmt)
            return parsed.replace(hour=8) if fmt in ("%Y-%m-%d", "%m/%d/%Y") else parsed
        except ValueError:
            continue
    raise HTTPException(status_code=422, detail={"message": "invalid input", "problems": [f"admission_date: cannot read {value!r}"]})


@app.post("/healora/predict")
def healora_predict(raw: dict[str, Any]):
    """Takes the JSON the Healora app sends and answers in the shape its own engine returns,
    so the app can switch engines by changing one URL. Scored by the champion of the `clinical` family."""
    loaded = get_loaded("clinical")
    schema = loaded.model.meta["input_schema"]
    accepted = set(schema["categorical"]) | set(schema["numeric"])
    record, notes, ignored = {}, [], []
    for key, value in raw.items():
        name = HEALORA_ALIASES.get(key.lower(), key.lower())
        if name in accepted:
            record[name] = value
        elif name not in ("name", "admission_date", "admission_datetime", "admission_time"):
            ignored.append(key)
    if isinstance(record.get("rcount"), str):
        record["rcount"] = record["rcount"].replace("+", "")
    if isinstance(record.get("gender"), str):
        record["gender"] = record["gender"].strip().upper()[:1]
    if isinstance(record.get("facid"), str):
        record["facid"] = record["facid"].strip().upper()
    admission = _parse_admission(raw.get("admission_datetime") or raw.get("admission_date"))
    record.setdefault("admit_month", admission.month)
    absent = [f for f in HEALORA_FLAGS if f in accepted and record.get(f) is None]
    for f in absent:
        record[f] = 0
    if absent:
        notes.append(f"condition flags not sent and counted as not present: {', '.join(absent)}")
    clean, warnings = validate_record(loaded.model, record, get_config("clinical").forbidden_columns)
    item = PredictItem(patient=clean, encounter_id=str(raw.get("encounter_id")) if raw.get("encounter_id") else None,
                       admitted_at=admission.replace(tzinfo=timezone.utc))
    pred = score("clinical", loaded, [item], [clean], [warnings])[0]
    probs = pred.bucket_probabilities
    labels = list(probs)
    index = labels.index(pred.bucket)
    discharge = admission + timedelta(days=pred.predicted_days)
    discharge = discharge.replace(minute=(discharge.minute // 15) * 15, second=0, microsecond=0)
    display = "%d %b %Y, %H:%M"
    health = sum(int(float(clean.get(f) or 0)) for f in ["dialysis", "asthma", "irondef", "pneum", "malnutrition", "hemo"])
    psych = sum(int(float(clean.get(f) or 0)) for f in ["substancedependence", "psychdisorder", "depress", "psychother"])
    name = str(raw.get("name", "Patient"))
    alerts = []
    if pred.long_stay:
        alerts.append(f"{name}: long stay likely ({pred.p_long_stay:.0%} chance of 7 days or more)")
    if max(probs.values()) < 0.5:
        alerts.append(f"{name}: low confidence, review manually")
    return {
        "prediction": pred.bucket, "confidence": round(probs[pred.bucket] * 100, 1), "class_index": index,
        "probabilities": {k: round(v * 100, 1) for k, v in probs.items()},
        "health_score": health, "psych_score": psych,
        "estimated_los_days": round(pred.predicted_days, 2), "weighted_los_days": round(pred.predicted_days, 2),
        "los_range_days": [round(pred.low, 2), round(pred.high, 2)],
        "estimated_discharge_date": discharge.strftime("%Y-%m-%d"), "estimated_discharge_time": discharge.strftime("%H:%M"),
        "estimated_discharge_datetime": discharge.strftime("%Y-%m-%dT%H:%M"), "estimated_discharge_display": discharge.strftime(display),
        "admission_date": admission.strftime("%Y-%m-%d"), "admission_time": admission.strftime("%H:%M"),
        "admission_datetime": admission.strftime("%Y-%m-%dT%H:%M"), "admission_display": admission.strftime(display),
        "alerts": alerts, "long_stay": pred.long_stay, "p_long_stay": pred.p_long_stay,
        "model": f"{loaded.model.meta.get('model_kind', 'model')} (los-clinical v{loaded.version})",
        "prediction_id": pred.prediction_id, "warnings": [*notes, *pred.warnings], "inputs_not_used_by_model": ignored,
    }
