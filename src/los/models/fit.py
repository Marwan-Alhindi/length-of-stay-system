"""Fits one model bundle from prepared frames, and scores it. No registry or database here."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from los.config import FamilyConfig
from los.data.split import true_class
from los.evaluation import metrics as M
from los.evaluation.baselines import MedianBaselines
from los.features.preprocess import Preprocessor, reference_profile
from los.models.bundle import LOSModel
from los.models.datasets import Frames
from los.models.decision import DecisionLayer
from los.models.gbm import fit_gbm, from_log, importance, to_log


def bucket_weights(y: np.ndarray, edges: list[float]) -> np.ndarray:
    """Each bucket gets the same total weight, so a rare bucket is not ignored."""
    cls = true_class(y, edges)
    counts = np.bincount(cls, minlength=len(edges) + 1).astype("float64")
    w = len(y) / (len(counts) * np.maximum(counts, 1.0))
    return w[cls]


def tune(cfg: FamilyConfig, X_fit, z_fit, X_val, y_val, base_params: dict, weight=None, log=print) -> dict:
    """Optuna search over the main LightGBM settings, on a sample, under a time budget."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t = cfg.training
    rng = np.random.default_rng(int(t["seed"]))
    n = min(len(X_fit), int(t["optuna_rows"]))
    idx = np.sort(rng.choice(len(X_fit), size=n, replace=False))
    Xs, zs = X_fit.iloc[idx], z_fit[idx]
    ws = None if weight is None else weight[idx]
    nv = min(len(X_val), 100_000)
    Xv, yv = X_val.iloc[:nv], y_val[:nv]
    zv = to_log(yv)

    def objective(trial: "optuna.Trial") -> float:
        params = {
            **base_params,
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 400, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-2, 20.0, log=True),
            "objective": trial.suggest_categorical("objective", ["l2", "huber", "l1"]),
        }
        model = fit_gbm("lightgbm", Xs, zs, Xv, zv, params, objective=params["objective"], rounds=600,
                        early_stopping=30, seed=int(t["seed"]), weight=ws)
        return float(np.abs(from_log(model.predict_log(Xv), cfg.target_cap) - yv).mean())

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=int(t["seed"])))
    study.enqueue_trial({k: base_params[k] for k in ("learning_rate", "num_leaves", "min_data_in_leaf",
                                                     "feature_fraction", "bagging_fraction", "lambda_l2", "objective")
                         if k in base_params})
    study.optimize(objective, n_trials=int(t["optuna_trials"]), timeout=float(t["time_budget_s"]))
    best = {**base_params, **study.best_params}
    log(f"  tuning: {len(study.trials)} trials, best validation MAE {study.best_value:.4f} days")
    return best


def safety_limits(cfg: FamilyConfig, champion: LOSModel | None, cal: pd.DataFrame) -> dict:
    """The champion's dangerous error rate and long-stay recall on the calibration rows.

    The challenger's decision layer is calibrated to be at least this safe. One standard error of
    margin is added, so that sampling noise alone does not push the challenger over the line when
    the gate checks the same thing on unseen rows.
    """
    if champion is None or len(cal) == 0:
        return {}
    try:
        pred = champion.predict(cal)
    except Exception:
        return {}  # the champion cannot read these rows (different inputs): no limits
    y = cal[cfg.target].to_numpy(dtype="float64")
    cls = true_class(y, cfg.bucket_edges)
    n = len(y)
    danger = float(((pred["bucket_index"].to_numpy() == 0) & (cls == len(cfg.bucket_edges))).mean())
    limits = {"champion_dangerous_rate": danger,
              "max_dangerous_rate": max(0.0, danger - float(np.sqrt(max(danger * (1 - danger), 1e-9) / n)))}
    is_long = y >= cfg.long_stay_days
    if is_long.any():
        recall = float(pred["long_stay"].to_numpy().astype(bool)[is_long].mean())
        se = float(np.sqrt(max(recall * (1 - recall), 1e-9) / int(is_long.sum())))
        limits.update({"champion_long_recall": recall, "min_long_recall": min(0.999, recall + se)})
    return limits


def fit_model(cfg: FamilyConfig, frames: Frames, feature_set: str | None = None, params: dict | None = None,
              do_tune: bool = False, candidates: list[str] | None = None, champion: LOSModel | None = None,
              log=print) -> tuple[LOSModel, dict]:
    t = cfg.training
    fs = cfg.feature_set(feature_set)
    seed = int(t["seed"])
    started = time.time()

    pre = Preprocessor(fs, cfg.forbidden_columns, int(t["max_category_levels"]), int(t["min_category_count"])).fit(frames.fit)
    X_fit, X_val, X_cal = pre.transform(frames.fit), pre.transform(frames.val), pre.transform(frames.cal)
    y_fit, y_val, y_cal = (frames.fit[cfg.target].to_numpy(dtype="float64"), frames.val[cfg.target].to_numpy(dtype="float64"),
                           frames.cal[cfg.target].to_numpy(dtype="float64"))
    z_fit, z_val = to_log(y_fit), to_log(y_val)
    weight = bucket_weights(y_fit, cfg.bucket_edges) if t.get("balance_buckets") else None

    params = {**t["params"], **(params or {})}
    if do_tune and int(t["optuna_trials"]) > 0:
        params = tune(cfg, X_fit, z_fit, X_val, y_val, params, weight=weight, log=log)

    rounds, stop = int(t["num_boost_round"]), int(t["early_stopping_rounds"])
    scores, fitted = {}, {}
    for kind in (candidates or t["candidates"]):
        t0 = time.time()
        model = fit_gbm(kind, X_fit, z_fit, X_val, z_val, params, objective=params.get("objective", "l2"),
                        rounds=rounds, early_stopping=stop, seed=seed, weight=weight)
        mae = float(np.abs(from_log(model.predict_log(X_val), cfg.target_cap) - y_val).mean())
        scores[kind] = {"val_mae": mae, "rounds": model.best_iteration, "seconds": round(time.time() - t0, 1)}
        fitted[kind] = model
        log(f"  {kind}: validation MAE {mae:.4f} days, {model.best_iteration} rounds, {time.time() - t0:.0f}s")
    best_kind = min(scores, key=lambda k: scores[k]["val_mae"])
    point = fitted[best_kind]

    lo_a, hi_a = float(t["interval"][0]), float(t["interval"][1])
    q_low = fit_gbm(best_kind, X_fit, z_fit, X_val, z_val, params, objective=("quantile", lo_a), rounds=rounds,
                    early_stopping=stop, seed=seed)
    q_high = fit_gbm(best_kind, X_fit, z_fit, X_val, z_val, params, objective=("quantile", hi_a), rounds=rounds,
                     early_stopping=stop, seed=seed)

    # Conformal step: widen (or narrow) the range until it covers the target share of calibration rows.
    z_cal = to_log(y_cal)
    s = np.maximum(q_low.predict_log(X_cal) - z_cal, z_cal - q_high.predict_log(X_cal))
    target_cov = hi_a - lo_a
    level = min(1.0, np.ceil((len(s) + 1) * target_cov) / len(s))
    delta = float(np.quantile(s, level))

    limits = safety_limits(cfg, champion, frames.cal)
    decision = DecisionLayer(cfg.bucket_edges, cfg.bucket_labels, cfg.long_stay_days)
    decision.fit(from_log(point.predict_log(X_cal), cfg.target_cap), y_cal, seed=seed,
                 max_dangerous_rate=limits.get("max_dangerous_rate"), min_long_recall=limits.get("min_long_recall"))
    if limits:
        log(f"  safety limits from the champion: dangerous rate at most {limits['max_dangerous_rate']:.4f}"
            + (f", long-stay recall at least {limits['min_long_recall']:.4f}" if "min_long_recall" in limits else ""))

    sample = X_fit.iloc[:: max(1, len(X_fit) // 200_000)]
    val_pred = from_log(point.predict_log(X_val), cfg.target_cap)
    pred_edges = np.unique(np.quantile(val_pred, np.linspace(0.1, 0.9, 9)))
    pred_shares = np.bincount(np.searchsorted(pred_edges, val_pred, side="right"), minlength=len(pred_edges) + 1) / len(val_pred)
    meta = {
        "family": cfg.family, "feature_set": fs.name, "as_of": frames.as_of, "periods": frames.periods,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_kind": best_kind, "candidates": scores, "params": params, "tuned": bool(do_tune),
        "counts": frames.counts, "dataset": frames.snapshot, "interval": [lo_a, hi_a],
        "thresholds": [float(x) for x in decision.thresholds_], "long_threshold": decision.long_threshold_,
        "conformal_delta": delta, "safety_limits": limits, "reference_profile": reference_profile(sample),
        "feature_importance": importance(point),
        "prediction_profile": {"edges": [float(e) for e in pred_edges], "shares": [float(x) for x in pred_shares]},
        "input_schema": {"categorical": pre.categorical, "numeric": pre.raw_numeric,
                         "strict_categories": {k: v for k, v in cfg.strict_categories.items() if k in pre.raw_columns},
                         "numeric_bounds": {k: v for k, v in cfg.numeric_bounds.items() if k in pre.raw_columns},
                         "optional": [c for c in cfg.optional_inputs if c in pre.raw_columns]},
        "fit_seconds": round(time.time() - started, 1),
    }
    model = LOSModel(cfg.family, fs.name, pre, point, q_low, q_high, delta, decision, cfg.target_cap, meta)
    return model, meta


def score(model: LOSModel, cfg: FamilyConfig, frame: pd.DataFrame) -> dict:
    """Metrics of one model on one frame."""
    if frame is None or len(frame) == 0:
        return {}
    censored = frame["censored"].fillna(0).astype(bool).to_numpy() if "censored" in frame.columns else None
    return M.evaluate(frame[cfg.target].to_numpy(), model.predict(frame), cfg, frame, censored)


def evaluate_all(model: LOSModel, cfg: FamilyConfig, frames: Frames) -> dict:
    """Scores on every evaluation frame, plus the baselines fitted on the same training rows."""
    base = MedianBaselines(cfg.baseline_groups).fit(frames.fit, cfg.target)
    out: dict = {"baselines": {}}
    for name in ("val", "fresh", "locked", "future"):
        frame = getattr(frames, name)
        if frame is None or len(frame) == 0:
            continue
        out[name] = score(model, cfg, frame)
        out["baselines"][name] = base.evaluate(frame, cfg.target)
    return out
