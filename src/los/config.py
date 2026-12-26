"""Family configuration. One YAML file per model family in configs/."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from los import settings


@dataclass
class FeatureSet:
    name: str
    categorical: list[str]
    numeric: list[str]
    derive: str | None = None  # name of a function in los.features.derived

    @property
    def raw_columns(self) -> list[str]:
        return [*self.categorical, *self.numeric]


@dataclass
class FamilyConfig:
    family: str
    description: str
    target: str = "los_days"
    id_col: str = "row_id"
    period_col: str = "period"
    group_col: str | None = None
    period_kind: str = "batch"  # "year" (calendar order matters) or "batch"
    feature_sets: dict[str, FeatureSet] = field(default_factory=dict)
    default_feature_set: str = "admission"
    forbidden_columns: list[str] = field(default_factory=list)
    strict_categories: dict[str, list[str]] = field(default_factory=dict)
    numeric_bounds: dict[str, list[float]] = field(default_factory=dict)
    optional_inputs: list[str] = field(default_factory=list)
    baseline_groups: list[list[str]] = field(default_factory=list)
    subgroups: list[str] = field(default_factory=list)
    target_cap: float = 120.0
    bucket_edges: list[float] = field(default_factory=lambda: [1.0, 2.0])
    bucket_labels: list[str] = field(default_factory=lambda: ["Within 1 Day", "Within 2 Days", "3+ Days"])
    long_stay_days: float = 7.0
    split: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    gate: dict[str, Any] = field(default_factory=dict)
    triggers: dict[str, Any] = field(default_factory=dict)
    auto_promote: bool = True
    maturity_days: float = 30.0
    servable: bool = True

    def feature_set(self, name: str | None = None) -> FeatureSet:
        return self.feature_sets[name or self.default_feature_set]

    @property
    def model_name(self) -> str:
        return f"los-{self.family}"


SPLIT_DEFAULTS = {"method": "hash", "holdout_fraction": 0.2, "val_fraction": 0.1, "cal_fraction": 0.1,
                  "window_periods": 4}
TRAINING_DEFAULTS = {
    "candidates": ["lightgbm"], "max_fit_rows": 1_500_000, "max_eval_rows": 400_000,
    "optuna_trials": 10, "optuna_rows": 300_000, "time_budget_s": 420, "retune_on_retrain": False,
    "num_boost_round": 2000, "early_stopping_rounds": 50, "interval": [0.1, 0.9], "seed": 42,
    "max_category_levels": 4000, "min_category_count": 20,
    "params": {"learning_rate": 0.06, "num_leaves": 127, "min_data_in_leaf": 100, "feature_fraction": 0.9,
               "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "cat_smooth": 20,
               "max_cat_to_onehot": 8, "objective": "l2"},
}
GATE_DEFAULTS = {
    "min_improvement": 0.01,          # challenger MAE must be at least 1% lower
    "bootstrap_samples": 300, "bootstrap_confidence": 0.95, "bootstrap_rows": 200_000,
    "guard_tolerance": 0.005,         # allowed noise on macro-F1 and long-stay recall (absolute)
    "dangerous_tolerance": 0.001,     # allowed noise on the dangerous error rate (absolute)
    "subgroup_max_worse": 0.05, "subgroup_min_rows": 500,
    "coverage_min": 0.77, "coverage_max": 0.83,
    "forget_tolerance": 0.01,
    "latency_ms_p95": 50.0,
    "min_fresh_rows": 1000,
}
TRIGGER_DEFAULTS = {"min_new_rows": 5000, "min_new_fraction": 0.05, "max_age_days": 90,
                    "psi_threshold": 0.2, "psi_top_features": 10, "accuracy_drop": 0.10,
                    "accuracy_window_days": 14, "accuracy_min_rows": 200}


def _merge(defaults: dict, override: dict | None) -> dict:
    out = dict(defaults)
    for k, v in (override or {}).items():
        out[k] = {**defaults[k], **v} if isinstance(v, dict) and isinstance(defaults.get(k), dict) else v
    return out


def _parse(raw: dict) -> FamilyConfig:
    sets: dict[str, FeatureSet] = {}
    for name, spec in raw.get("feature_sets", {}).items():
        cat, num = list(spec.get("categorical", [])), list(spec.get("numeric", []))
        if spec.get("extends"):
            base = sets[spec["extends"]]
            cat, num = [*base.categorical, *cat], [*base.numeric, *num]
        sets[name] = FeatureSet(name, cat, num, spec.get("derive") or (sets[spec["extends"]].derive if spec.get("extends") else None))
    cfg = FamilyConfig(
        family=raw["family"], description=raw.get("description", ""),
        target=raw.get("target", "los_days"), id_col=raw.get("id_col", "row_id"),
        period_col=raw.get("period_col", "period"), group_col=raw.get("group_col"),
        period_kind=raw.get("period_kind", "batch"), feature_sets=sets,
        default_feature_set=raw.get("default_feature_set", next(iter(sets), "admission")),
        forbidden_columns=list(raw.get("forbidden_columns", [])),
        strict_categories={k: [str(x) for x in v] for k, v in raw.get("strict_categories", {}).items()},
        numeric_bounds={k: [float(a), float(b)] for k, (a, b) in raw.get("numeric_bounds", {}).items()},
        optional_inputs=list(raw.get("optional_inputs", [])),
        baseline_groups=[list(g) for g in raw.get("baseline_groups", [])],
        subgroups=list(raw.get("subgroups", [])),
        target_cap=float(raw.get("target_cap", 120)),
        bucket_edges=[float(x) for x in raw.get("bucket_edges", [1, 2])],
        bucket_labels=list(raw.get("bucket_labels", ["Within 1 Day", "Within 2 Days", "3+ Days"])),
        long_stay_days=float(raw.get("long_stay_days", 7)),
        split=_merge(SPLIT_DEFAULTS, raw.get("split")),
        training=_merge(TRAINING_DEFAULTS, raw.get("training")),
        gate=_merge(GATE_DEFAULTS, raw.get("gate")),
        triggers=_merge(TRIGGER_DEFAULTS, raw.get("triggers")),
        auto_promote=bool(raw.get("auto_promote", True)),
        maturity_days=float(raw.get("maturity_days", 30)),
        servable=bool(raw.get("servable", True)),
    )
    # The leakage rule is enforced here, once, for every feature set.
    for fs in cfg.feature_sets.values():
        leaked = sorted(set(fs.raw_columns) & set(cfg.forbidden_columns))
        if leaked:
            raise ValueError(f"{cfg.family}/{fs.name}: forbidden (leakage) columns used as features: {leaked}")
        if cfg.target in fs.raw_columns:
            raise ValueError(f"{cfg.family}/{fs.name}: the target cannot be a feature")
    return cfg


def load_config_file(path: Path) -> FamilyConfig:
    return _parse(yaml.safe_load(Path(path).read_text()))


@lru_cache(maxsize=None)
def get_config(family: str) -> FamilyConfig:
    path = settings.CONFIG_DIR / f"{family}.yaml"
    if not path.exists():
        raise KeyError(f"unknown family {family!r}: no {path}")
    return load_config_file(path)


def list_families() -> list[str]:
    return sorted(p.stem for p in settings.CONFIG_DIR.glob("*.yaml"))
