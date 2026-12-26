"""All the numbers we judge a model by. The same function scores champions, challengers and baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from los.config import FamilyConfig
from los.data.split import true_class


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, dtype="float64"), np.asarray(pred, dtype="float64")
    err = pred - y
    ss_res, ss_tot = float((err ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"n": int(len(y)), "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "median_ae": float(np.median(np.abs(err))), "bias": float(err.mean()),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


def evaluate(y: np.ndarray, pred: pd.DataFrame, cfg: FamilyConfig, frame: pd.DataFrame | None = None,
             censored: np.ndarray | None = None) -> dict:
    """pred is the output of LOSModel.predict. Rows marked censored (stay not finished) are left out of
    the error numbers, because their true stay is not known, but still count as long stays."""
    y = np.asarray(y, dtype="float64")
    known = np.ones(len(y), dtype=bool) if censored is None else ~np.asarray(censored, dtype=bool)
    days = pred["predicted_days"].to_numpy()
    m = point_metrics(y[known], days[known])

    n_classes = len(cfg.bucket_edges) + 1
    cls = true_class(y, cfg.bucket_edges)
    pcls = pred["bucket_index"].to_numpy()
    labels = list(range(n_classes))
    m["macro_f1"] = float(f1_score(cls[known], pcls[known], average="macro", labels=labels, zero_division=0))
    m["accuracy"] = float((cls[known] == pcls[known]).mean())
    prec, rec, f1, sup = precision_recall_fscore_support(cls[known], pcls[known], labels=labels, average=None, zero_division=0)
    m["per_bucket"] = {cfg.bucket_labels[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                              "f1": float(f1[i]), "support": int(sup[i])} for i in labels}
    # the costly mistake: we said the shortest bucket, the truth was the longest
    m["dangerous_error_rate"] = float(((pcls == 0) & (cls == n_classes - 1))[known].mean())

    is_long = y >= cfg.long_stay_days
    m["long_stay_prevalence"] = float(is_long.mean())
    if "long_stay" in pred.columns and is_long.any():
        flagged = pred["long_stay"].to_numpy().astype(bool)
        m["long_stay_recall"] = float(flagged[is_long].mean())
        m["long_stay_precision"] = float(is_long[flagged].mean()) if flagged.any() else 0.0
    else:
        m["long_stay_recall"] = float("nan")
        m["long_stay_precision"] = float("nan")

    low, high = pred["low"].to_numpy(), pred["high"].to_numpy()
    m["coverage"] = float(((y >= low) & (y <= high))[known].mean())
    m["range_width"] = float((high - low)[known].mean())

    m["subgroups"] = {}
    if frame is not None:
        abs_err = np.abs(days - y)
        for col in cfg.subgroups:
            if col not in frame.columns:
                continue
            g = pd.DataFrame({"level": frame[col].astype(object).to_numpy(), "ae": abs_err})[known]
            agg = g.groupby("level", dropna=True)["ae"].agg(["size", "mean"]).sort_values("size", ascending=False).head(25)
            m["subgroups"][col] = {str(k): {"n": int(r["size"]), "mae": float(r["mean"])} for k, r in agg.iterrows()}
    return m


def flat(metrics: dict, prefix: str) -> dict[str, float]:
    """Scalar metrics only, with a prefix, ready for MLflow."""
    return {f"{prefix}_{k}": float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
