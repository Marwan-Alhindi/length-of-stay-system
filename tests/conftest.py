"""A small synthetic family ("toy") in a throwaway folder, so the whole loop can be tested in seconds
without touching the real data, registry or database."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

TOY_YAML = """
family: toy
description: Synthetic family for tests.
period_kind: year
default_feature_set: admission
feature_sets:
  admission:
    categorical: [dx, sex]
    numeric: [age]
forbidden_columns: [disposition]
strict_categories:
  sex: [M, F]
numeric_bounds:
  age: [0, 120]
optional_inputs: []
baseline_groups: [[dx]]
subgroups: [sex]
target_cap: 60
long_stay_days: 7
split: {method: hash, holdout_fraction: 0.25, val_fraction: 0.1, cal_fraction: 0.15, window_periods: 2}
training:
  candidates: [lightgbm]
  optuna_trials: 0
  num_boost_round: 150
  early_stopping_rounds: 20
  min_category_count: 5
  params: {learning_rate: 0.1, num_leaves: 15, min_data_in_leaf: 20, objective: l1}
gate: {min_fresh_rows: 200, subgroup_min_rows: 100, coverage_min: 0.70, coverage_max: 0.90, bootstrap_samples: 100, latency_ms_p95: 400}
triggers: {min_new_rows: 500, accuracy_min_rows: 50}
maturity_days: 10
"""


def make_period(year: int, n: int = 6000, shift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """LOS depends on the diagnosis, age and sex.

    `shift` is the share of rows that carry a diagnosis code the past never had ("D9", long stays).
    That is what drift looked like in real data in 2020: a new code appears and brings long stays.
    """
    rng = np.random.default_rng(seed + year)
    dx = rng.choice([f"D{i}" for i in range(8)], size=n).astype(object)
    base = {f"D{i}": 0.5 + 0.28 * i for i in range(8)}
    base["D9"] = 2.5
    dx[rng.random(n) < shift] = "D9"
    age = rng.integers(18, 95, size=n).astype(float)
    sex = rng.choice(["M", "F"], size=n)
    mu = np.array([base[d] for d in dx]) + 0.008 * age + np.where(sex == "M", 0.05, 0.0)
    y = np.clip(np.round(np.exp(mu + rng.normal(0, 0.35, size=n))), 1, 60)
    return pd.DataFrame({"row_id": year * 10_000_000 + np.arange(n), "los_days": y.astype("float32"),
                         "dx": pd.Categorical(dx), "sex": pd.Categorical(sex), "age": age.astype("float32"),
                         "disposition": pd.Categorical(rng.choice(["home", "other"], size=n))})


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """Points every path and connection of the package at a temp folder and stores two toy periods."""
    from los import config, db, settings
    from los.data import store
    from los.registry import registry

    root = tmp_path_factory.mktemp("los_home")
    mp = pytest.MonkeyPatch()
    data = root / "data"
    for name, value in {
        "ROOT": root, "DATA_DIR": data, "RAW_DIR": data / "raw", "PARQUET_DIR": data / "parquet",
        "INCOMING_DIR": data / "incoming", "QUARANTINE_DIR": data / "quarantine", "REPORTS_DIR": root / "reports",
        "CONFIG_DIR": root / "configs", "ARTIFACT_DIR": root / "mlartifacts",
        "DATABASE_URL": f"sqlite:///{root / 'los.db'}", "MLFLOW_TRACKING_URI": f"sqlite:///{root / 'mlflow.db'}",
        "MODEL_POLL_SECONDS": 3600.0,
    }.items():
        mp.setattr(settings, name, value)
    (root / "configs").mkdir()
    (root / "configs" / "toy.yaml").write_text(TOY_YAML)
    settings.ensure_dirs()
    config.get_config.cache_clear()
    db.reset_engine()
    registry._cache.clear()
    store.write_period("toy", 2020, make_period(2020))
    store.write_period("toy", 2021, make_period(2021))
    yield root
    db.reset_engine()
    registry._cache.clear()
    config.get_config.cache_clear()
    mp.undo()
