"""One retrain, start to finish: frames -> train -> register -> gate -> publish or reject.

The worker, the CLI and the replay all call retrain(). Nothing here touches the serving
process: the API only notices the result when the champion alias moves.
"""
from __future__ import annotations

import hashlib
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

from los import db
from los.config import FamilyConfig, get_config
from los.evaluation import metrics as M
from los.evaluation.gate import GateDecision, run_gate
from los.models import fit as F
from los.models.bundle import LOSModel
from los.models.datasets import Frames, build_frames
from los.registry import registry


@dataclass
class RetrainResult:
    family: str
    training_run_id: int
    version: int | None
    status: str                 # promoted, rejected, waiting_approval, failed
    decision: GateDecision | None
    evaluation: dict
    meta: dict
    champion_before: int | None
    error: str | None = None

    def summary(self) -> str:
        if self.status == "failed":
            return f"{self.family}: retrain failed: {self.error}"
        fresh = self.evaluation.get("fresh", {})
        failed = "" if not self.decision or self.decision.passed else f" (failed: {', '.join(self.decision.failed())})"
        return (f"{self.family}: v{self.version} {self.status}{failed}; fresh MAE {fresh.get('mae', float('nan')):.4f}, "
                f"macro-F1 {fresh.get('macro_f1', float('nan')):.4f}; champion before: "
                f"{'none' if self.champion_before is None else 'v' + str(self.champion_before)}")


def code_version() -> str:
    """Hash of the package source: identifies the code a model was trained with."""
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _record_dataset(s, family: str, snapshot: dict) -> int:
    row = s.query(db.Dataset).filter_by(family=family, content_hash=snapshot["content_hash"]).first()
    if row is None:
        row = db.Dataset(family=family, content_hash=snapshot["content_hash"], files=snapshot["files"],
                         row_count=snapshot["row_count"])
        s.add(row)
        s.flush()
    return row.id


def retrain(family: str, as_of: int | None = None, trigger: str = "manual", feature_set: str | None = None,
            tune: bool | None = None, auto_promote: bool | None = None, cfg: FamilyConfig | None = None,
            write_report: bool = True, log=print) -> RetrainResult:
    cfg = cfg or get_config(family)
    auto_promote = cfg.auto_promote if auto_promote is None else auto_promote
    champion_version = registry.get_alias(family, "champion")
    champion: LOSModel | None = registry.load_bundle(family, champion_version) if champion_version else None

    with db.session() as s:
        run = db.TrainingRun(family=family, trigger=trigger[:200], status="running", as_of=as_of)
        s.add(run)
        s.flush()
        run_id = run.id

    try:
        champion_as_of = champion.meta.get("as_of") if champion is not None else None
        frames: Frames = build_frames(cfg, as_of, feature_set, champion_as_of, log=log)
        log(f"{family}: training as of period {frames.as_of} on periods {frames.periods} ({frames.counts})")

        # A first model is tuned. Later ones reuse the champion's settings unless the config asks to retune.
        do_tune = (champion is None or bool(cfg.training["retune_on_retrain"])) if tune is None else tune
        base_params = None if champion is None or do_tune else champion.meta.get("params")
        model, meta = F.fit_model(cfg, frames, feature_set, params=base_params, do_tune=do_tune, champion=champion, log=log)
        meta["code_version"] = code_version()
        meta["trigger"] = trigger
        evaluation = F.evaluate_all(model, cfg, frames)

        flat = {}
        for name in ("val", "fresh", "locked", "future"):
            if evaluation.get(name):
                flat.update(M.flat(evaluation[name], name))
                flat[f"{name}_baseline_mae"] = evaluation["baselines"][name]["best_mae"]
        with tempfile.TemporaryDirectory() as tmp:
            bundle_path = model.save(Path(tmp) / registry.BUNDLE_NAME)
            params = {**{f"lgb_{k}": v for k, v in meta["params"].items()}, "model_kind": meta["model_kind"],
                      "feature_set": meta["feature_set"], "as_of": frames.as_of, "periods": frames.periods,
                      "fit_rows": frames.counts["fit"], "dataset_hash": frames.snapshot["content_hash"],
                      "code_version": meta["code_version"], "tuned": meta["tuned"]}
            version, mlflow_run = registry.register(
                family, bundle_path, params, flat,
                tags={"as_of": frames.as_of, "dataset_hash": frames.snapshot["content_hash"], "trigger": trigger,
                      "code_version": meta["code_version"], "feature_set": meta["feature_set"]},
                extra_files={"evaluation.json": registry.dumps(evaluation), "meta.json": registry.dumps(
                    {k: v for k, v in meta.items() if k != "reference_profile"})})
        model.meta["version"] = version
        log(f"{family}: registered challenger v{version}")

        decision = run_gate(cfg, model, champion, frames)
        for c in decision.checks:
            log(f"  gate {'PASS' if c.passed else 'FAIL'} {c.name}: champion={c.champion_value} challenger={c.challenger_value} {c.detail}")

        if decision.passed and auto_promote:
            registry.promote(family, version, "bootstrap" if champion is None else "auto",
                             reason=f"gate passed ({trigger})")
            status = "promoted"
        elif decision.passed:
            status = "waiting_approval"
        else:
            registry.reject(family, version)
            status = "rejected"

        with db.session() as s:
            run = s.get(db.TrainingRun, run_id)
            run.dataset_id = _record_dataset(s, family, frames.snapshot)
            run.status, run.model_version, run.mlflow_run_id, run.as_of = status, version, mlflow_run, frames.as_of
            run.metrics = {"fresh": {k: v for k, v in evaluation.get("fresh", {}).items() if not isinstance(v, dict)},
                           "gate": decision.to_dict(), "counts": frames.counts}
            run.finished_at = db.now()
            for c in decision.checks:
                s.add(db.GateResult(training_run_id=run_id, check_name=c.name, champion_value=c.champion_value,
                                    challenger_value=c.challenger_value, threshold=c.threshold[:200], passed=c.passed,
                                    detail=c.detail))
        result = RetrainResult(family, run_id, version, status, decision, evaluation, meta, champion_version)
        if write_report:
            try:
                from los.monitoring import reports
                reports.write_run_report(cfg, result)
            except Exception as e:  # a report must never break a retrain
                log(f"  report not written: {e!r}")
        log(result.summary())
        return result
    except Exception as e:
        err = f"{e!r}\n{traceback.format_exc()[-1500:]}"
        with db.session() as s:
            run = s.get(db.TrainingRun, run_id)
            run.status, run.error, run.finished_at = "failed", err, db.now()
        log(f"{family}: retrain failed: {e!r}")
        return RetrainResult(family, run_id, None, "failed", None, {}, {}, champion_version, error=repr(e))


def approve(family: str, version: int, reason: str = "approved by a person") -> dict:
    """Manual publish of a challenger that passed the gate while auto_promote was off."""
    res = registry.promote(family, version, "manual", reason)
    with db.session() as s:
        run = s.query(db.TrainingRun).filter_by(family=family, model_version=version).order_by(db.TrainingRun.id.desc()).first()
        if run is not None:
            run.status = "promoted"
    return res
