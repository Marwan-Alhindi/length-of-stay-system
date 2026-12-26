"""One interface over LightGBM, XGBoost and CatBoost.

Models are trained on log1p(days), because stays are skewed. An objective is either a
point objective ("l2", "huber", "l1") or a quantile ("quantile", alpha).
Parameters are given in LightGBM's names and translated for the other two libraries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("lightgbm", "xgboost", "catboost")


@dataclass
class FittedModel:
    kind: str
    booster: Any
    best_iteration: int
    feature_names: list[str]
    cat_features: list[str]

    def predict_log(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names]
        if self.kind == "lightgbm":
            return np.asarray(self.booster.predict(X, num_iteration=self.best_iteration or None))
        if self.kind == "xgboost":
            import xgboost as xgb

            d = xgb.DMatrix(X, enable_categorical=True)
            return np.asarray(self.booster.predict(d, iteration_range=(0, self.best_iteration or 0)))
        if self.kind == "catboost":
            return np.asarray(self.booster.predict(_catboost_frame(X, self.cat_features)))
        raise ValueError(self.kind)


def _catboost_frame(X: pd.DataFrame, cat_features: list[str]) -> pd.DataFrame:
    out = X.copy()
    for c in cat_features:
        out[c] = out[c].astype(object).where(out[c].notna(), "NA").astype(str)
    return out


def _is_quantile(objective) -> bool:
    return isinstance(objective, (tuple, list)) and objective[0] == "quantile"


def fit_gbm(kind: str, X_fit: pd.DataFrame, z_fit: np.ndarray, X_val: pd.DataFrame, z_val: np.ndarray,
            params: dict, objective="l2", rounds: int = 2000, early_stopping: int = 50, seed: int = 42,
            weight: np.ndarray | None = None, threads: int = 0) -> FittedModel:
    cats = [c for c in X_fit.columns if isinstance(X_fit[c].dtype, pd.CategoricalDtype)]
    names = list(X_fit.columns)
    p = dict(params)
    p.pop("objective", None)

    if kind == "lightgbm":
        import lightgbm as lgb

        lp = {"verbosity": -1, "seed": seed, "num_threads": threads, "deterministic": True, "force_row_wise": True,
              **{k: v for k, v in p.items()}}
        if _is_quantile(objective):
            lp.update(objective="quantile", alpha=float(objective[1]), metric="quantile")
        else:
            lp.update(objective={"l2": "regression", "huber": "huber", "l1": "regression_l1"}[objective], metric="l1")
            if objective == "huber":
                lp.setdefault("alpha", 0.9)
        dfit = lgb.Dataset(X_fit, label=z_fit, weight=weight, free_raw_data=False)
        dval = lgb.Dataset(X_val, label=z_val, reference=dfit)
        booster = lgb.train(lp, dfit, num_boost_round=rounds, valid_sets=[dval],
                            callbacks=[lgb.early_stopping(early_stopping, verbose=False)])
        return FittedModel(kind, booster, int(booster.best_iteration or rounds), names, cats)

    if kind == "xgboost":
        import xgboost as xgb

        xp = {"eta": p.get("learning_rate", 0.06), "max_leaves": int(p.get("num_leaves", 63)), "max_depth": 0,
              "grow_policy": "lossguide", "tree_method": "hist", "min_child_weight": max(1.0, p.get("min_data_in_leaf", 50) / 10),
              "subsample": p.get("bagging_fraction", 0.8), "colsample_bytree": p.get("feature_fraction", 0.9),
              "lambda": p.get("lambda_l2", 1.0), "max_cat_to_onehot": int(p.get("max_cat_to_onehot", 8)),
              "seed": seed, "nthread": threads or -1, "verbosity": 0}
        if _is_quantile(objective):
            xp.update(objective="reg:quantileerror", quantile_alpha=float(objective[1]))
        else:
            xp.update(objective={"l2": "reg:squarederror", "huber": "reg:pseudohubererror", "l1": "reg:absoluteerror"}[objective],
                      eval_metric="mae")
        dfit = xgb.DMatrix(X_fit, label=z_fit, weight=weight, enable_categorical=True)
        dval = xgb.DMatrix(X_val, label=z_val, enable_categorical=True)
        booster = xgb.train(xp, dfit, num_boost_round=rounds, evals=[(dval, "val")],
                            early_stopping_rounds=early_stopping, verbose_eval=False)
        best = int(getattr(booster, "best_iteration", rounds - 1)) + 1
        return FittedModel(kind, booster, best, names, cats)

    if kind == "catboost":
        from catboost import CatBoostRegressor, Pool

        depth = int(min(10, max(4, math.ceil(math.log2(max(2, p.get("num_leaves", 63)))))))
        if _is_quantile(objective):
            loss = f"Quantile:alpha={float(objective[1])}"
        else:
            loss = {"l2": "RMSE", "huber": "Huber:delta=1.0", "l1": "MAE"}[objective]
        model = CatBoostRegressor(loss_function=loss, eval_metric=("MAE" if not _is_quantile(objective) else loss),
                                  learning_rate=p.get("learning_rate", 0.06), depth=depth, iterations=rounds,
                                  l2_leaf_reg=max(1.0, p.get("lambda_l2", 1.0) * 3), random_seed=seed,
                                  thread_count=threads or -1, verbose=False, allow_writing_files=False,
                                  od_type="Iter", od_wait=early_stopping)
        pfit = Pool(_catboost_frame(X_fit, cats), label=z_fit, weight=weight, cat_features=cats)
        pval = Pool(_catboost_frame(X_val, cats), label=z_val, cat_features=cats)
        model.fit(pfit, eval_set=pval, use_best_model=True)
        return FittedModel(kind, model, int(model.get_best_iteration() or rounds) + 1, names, cats)

    raise ValueError(f"unknown model kind {kind!r}")


def to_log(y: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(np.asarray(y, dtype="float64"), 0, None))


def from_log(z: np.ndarray, cap: float) -> np.ndarray:
    return np.clip(np.expm1(np.asarray(z, dtype="float64")), 0.0, cap)


def importance(model: FittedModel) -> list[str]:
    """Feature names, most important first (by total gain)."""
    try:
        if model.kind == "lightgbm":
            gain = dict(zip(model.feature_names, model.booster.feature_importance(importance_type="gain")))
        elif model.kind == "xgboost":
            gain = model.booster.get_score(importance_type="total_gain")
        else:
            gain = dict(zip(model.feature_names, model.booster.get_feature_importance()))
    except Exception:
        return list(model.feature_names)
    ranked = sorted(model.feature_names, key=lambda f: -float(gain.get(f, 0.0)))
    return ranked
