"""Replays history to test the retrain loop itself.

The store already holds many periods. We pretend to be at an early period, publish a first
champion, then reveal one period at a time and let the normal machinery decide: do the
triggers fire, is a challenger trained, does the gate promote it. Nothing here is special
replay logic: it calls the same trigger check and the same retrain() the worker uses.
"""
from __future__ import annotations

import numpy as np

from los import pipeline
from los.config import get_config
from los.data import store
from los.models.datasets import needed_columns
from los.monitoring import drift as drift_mod
from los.registry import registry
from los.worker import triggers


def _drift_of_period(cfg, champion, period: int) -> dict:
    df = store.load(cfg.family, [period], needed_columns(cfg, champion.feature_set))
    if len(df) > 200_000:
        df = df.iloc[np.random.default_rng(1).choice(len(df), 200_000, replace=False)]
    return drift_mod.drift(champion, df, top=int(cfg.triggers["psi_top_features"]))


def replay(family: str, start: int, end: int | None = None, log=print) -> list[dict]:
    cfg = get_config(family)
    periods = [p for p in store.list_periods(family) if p >= start and (end is None or p <= end)]
    if registry.get_alias(family, "champion") is not None:
        raise RuntimeError(f"{family} already has a champion: a replay needs an empty registry for this family")
    steps: list[dict] = []
    for i, period in enumerate(periods):
        champion_version = registry.get_alias(family, "champion")
        step: dict = {"period": period, "champion_before": champion_version}
        if champion_version is not None:
            champion = registry.load_bundle(family, champion_version)
            d = _drift_of_period(cfg, champion, period)
            step.update(max_psi=d["max_psi"], worst_feature=d["worst_feature"])
        reasons = triggers.check(cfg, as_of=period)
        if step.get("max_psi", 0) > float(cfg.triggers["psi_threshold"]):
            reasons.append(f"drift: PSI {step['max_psi']:.2f} on {step['worst_feature']}")
        step["trigger"] = "; ".join(reasons)
        if not reasons:
            step["status"] = "no retrain"
            steps.append(step)
            continue
        log(f"--- replay {family}: period {period} arrives ({step['trigger']})")
        result = pipeline.retrain(family, as_of=period, trigger=("replay: " + step["trigger"])[:200], log=log)
        step["status"], step["version"] = result.status, result.version
        if result.decision is not None:
            step["failed"] = result.decision.failed()
            step["challenger_mae"] = result.decision.challenger_metrics.get("mae")
            step["champion_mae"] = result.decision.champion_metrics.get("mae")
            step["challenger_f1"] = result.decision.challenger_metrics.get("macro_f1")
            step["champion_f1"] = result.decision.champion_metrics.get("macro_f1")
            step["challenger_coverage"] = result.decision.challenger_metrics.get("coverage")
            step["champion_coverage"] = result.decision.champion_metrics.get("coverage")
        step["baseline_mae"] = (result.evaluation.get("baselines", {}).get("fresh") or {}).get("best_mae")
        steps.append(step)
    try:
        from los.monitoring import reports
        reports.write_replay_report(family, steps)
        reports.write_status_page()
    except Exception as e:
        log(f"replay report not written: {e!r}")
    return steps
