"""The pooled-model experiment promised in the design: is one model over all datasets better than
one model per family?

The families share no columns, so pooling means one wide table where each family fills its own
columns and leaves the others empty, plus a column that says which source a row came from. One
LightGBM is trained on all of it. Each family is then scored on its own holdout rows, next to a
model trained on that family alone with the same settings and the same rows.

Run:  .venv/bin/python scripts/pooled_experiment.py
Writes reports/pooled_experiment.json and prints a table.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from los import settings
from los.config import get_config
from los.data import split, store
from los.features import derived
from los.models.datasets import needed_columns
from los.models.gbm import fit_gbm, from_log, to_log

FAMILIES = {"sparcs": [2023], "clinical": [0], "diabetes": [0], "nhds": [2010], "icu": [0, 1, 2]}
PER_FAMILY_ROWS = 150_000
PARAMS = {"learning_rate": 0.06, "num_leaves": 127, "min_data_in_leaf": 60, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "objective": "l1"}


def family_frame(family: str, periods: list[int]) -> pd.DataFrame:
    cfg = get_config(family)
    df = store.load(family, periods, needed_columns(cfg))
    if len(df) > PER_FAMILY_ROWS:
        df = df.iloc[np.sort(np.random.default_rng(42).choice(len(df), PER_FAMILY_ROWS, replace=False))]
    fs = cfg.feature_set()
    roles = split.assign_roles(df.assign(**{cfg.period_col: max(periods)}), cfg, as_of=max(periods))
    base, extra = derived.apply(fs.derive, df[fs.raw_columns])
    out = pd.DataFrame(index=df.index)
    for c in fs.categorical:
        out[f"{family}__{c}"] = base[c].astype(object).astype("string").astype("category")
    for c in [*fs.numeric, *extra]:
        out[f"{family}__{c}"] = pd.to_numeric(base[c], errors="coerce").astype("float32")
    out["source"] = family
    out["y"] = np.minimum(df[cfg.target].to_numpy(dtype="float64"), cfg.target_cap)
    out["role"] = np.where(roles == "holdout", "test", np.where(np.isin(roles, ["val", "cal"]), "val", "fit"))
    return out.reset_index(drop=True)


def fit_and_score(train: pd.DataFrame, features: list[str], cap: float = 600.0):
    fit, val = train[train["role"] == "fit"], train[train["role"] == "val"]
    model = fit_gbm("lightgbm", fit[features], to_log(fit["y"]), val[features], to_log(val["y"]), PARAMS,
                    objective="l1", rounds=1500, early_stopping=40)
    return model


def main() -> None:
    frames = {f: family_frame(f, p) for f, p in FAMILIES.items()}
    # One wide table: every family keeps its own columns and is empty in everyone else's.
    columns = list(dict.fromkeys(c for f in frames.values() for c in f.columns))
    categorical = {c for f in frames.values() for c in f.columns if isinstance(f[c].dtype, pd.CategoricalDtype)}
    parts = []
    for f in frames.values():
        g = f.copy()
        for c in g.columns:
            if c in categorical:
                g[c] = g[c].astype(object)
        parts.append(g.reindex(columns=columns))
    wide = pd.concat(parts, ignore_index=True)
    for c in [*categorical, "source"]:
        wide[c] = wide[c].astype("category")
    for c in columns:
        if c not in categorical and c not in ("source", "role", "y"):
            wide[c] = wide[c].astype("float32")
    features = [c for c in wide.columns if c not in ("y", "role")]
    t0 = time.time()
    pooled = fit_and_score(wide, features)
    pooled_seconds = time.time() - t0

    rows = []
    for family, frame in frames.items():
        own_features = [c for c in frame.columns if c not in ("y", "role", "source")]
        own = fit_and_score(frame, own_features)
        test_own = frame[frame["role"] == "test"]
        test_pool = wide[(wide["source"] == family) & (wide["role"] == "test")]
        cap = get_config(family).target_cap
        mae_own = float(np.abs(from_log(own.predict_log(test_own[own_features]), cap) - test_own["y"]).mean())
        mae_pool = float(np.abs(from_log(pooled.predict_log(test_pool[features]), cap) - test_pool["y"]).mean())
        rows.append({"family": family, "test_rows": int(len(test_own)), "own_model_mae": round(mae_own, 4),
                     "pooled_model_mae": round(mae_pool, 4), "pooled_vs_own": f"{(mae_pool / mae_own - 1):+.1%}"})
    result = {"rows_per_family_cap": PER_FAMILY_ROWS, "pooled_columns": len(features), "pooled_fit_seconds": round(pooled_seconds, 1),
              "results": rows}
    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.REPORTS_DIR / "pooled_experiment.json").write_text(json.dumps(result, indent=1))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"pooled table: {len(wide):,} rows x {len(features)} columns")


if __name__ == "__main__":
    main()
