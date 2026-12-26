"""Drift: has the data moved away from what the model was trained on?

PSI (population stability index) compares two distributions bin by bin:
sum over bins of (actual - expected) * ln(actual / expected).
Under 0.1 is stable, 0.1 to 0.2 is a small move, above 0.2 is a real shift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los.models.bundle import LOSModel

EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype="float64"), EPS, None)
    a = np.clip(np.asarray(actual, dtype="float64"), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def feature_psi(profile: dict, X: pd.DataFrame) -> dict[str, float]:
    """PSI of every feature in X against the training profile stored in the model."""
    out = {}
    for name, ref in profile.items():
        if name not in X.columns or len(X) == 0:
            continue
        s = X[name]
        if ref["kind"] == "categorical":
            shares = s.astype(object).where(s.notna(), "__missing__").astype(str).value_counts(normalize=True)
            levels = list(ref["levels"])
            expected = np.array([ref["levels"][k] for k in levels] + [ref["other"]])
            actual_known = np.array([float(shares.get(k, 0.0)) for k in levels])
            actual = np.append(actual_known, max(0.0, 1.0 - actual_known.sum()))
            out[name] = psi(expected, actual)
        else:
            if not ref["edges"]:
                continue
            v = s.to_numpy(dtype="float64")
            ok = v[~np.isnan(v)]
            idx = np.searchsorted(np.asarray(ref["edges"]), ok, side="right")
            actual = np.bincount(idx, minlength=len(ref["edges"]) + 1) / max(1, len(v))
            expected = np.asarray(ref["shares"])
            out[name] = psi(np.append(expected, ref["missing"]), np.append(actual, float(np.isnan(v).mean())))
    return out


def drift(model: LOSModel, raw: pd.DataFrame, top: int | None = None) -> dict:
    """Drift of a raw frame against the model's training data. `top` limits the check to the most important features."""
    X = model.preprocessor.transform(raw)
    scores = feature_psi(model.meta.get("reference_profile", {}), X)
    important = model.meta.get("feature_importance") or list(scores)
    watched = [f for f in important if f in scores][: top or len(scores)]
    worst = max(watched, key=lambda f: scores[f]) if watched else None
    return {"rows": int(len(raw)), "features": {k: round(v, 5) for k, v in sorted(scores.items(), key=lambda kv: -kv[1])},
            "watched": watched, "max_psi": float(scores[worst]) if worst else 0.0, "worst_feature": worst}
