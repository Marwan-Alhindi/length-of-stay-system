"""Who is used for what. Every row gets one role:

fit      trains the model
val      early stopping and tuning
cal      calibrates the decision layer and the prediction range
holdout  never used for training by any model version. The gate scores on these rows.

The holdout is chosen by a hash of the row id (or the patient id when the family has one),
so a row keeps its role forever, no matter when or how often we retrain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los.config import FamilyConfig

ROLES = ("fit", "val", "cal", "holdout")


def unit_hash(ids: pd.Series, salt: str = "los-split-v1") -> np.ndarray:
    """Stable number in [0, 1) per id."""
    h = pd.util.hash_pandas_object(ids.reset_index(drop=True), index=False, hash_key=(salt + "0" * 16)[:16])
    return (h.to_numpy() % np.uint64(1_000_000)) / 1_000_000.0


def true_class(y: np.ndarray, edges: list[float]) -> np.ndarray:
    """0 for y <= edges[0], 1 for y <= edges[1], ..., last class above the last edge."""
    return np.searchsorted(np.asarray(edges, dtype="float64"), np.asarray(y, dtype="float64"), side="left")


def window_periods(cfg: FamilyConfig, available: list[int], as_of: int) -> list[int]:
    past = sorted(p for p in available if p <= as_of)
    return past[-int(cfg.split["window_periods"]):]


def _hash_roles(df: pd.DataFrame, cfg: FamilyConfig, calib_mask: np.ndarray) -> np.ndarray:
    s = cfg.split
    key = df[cfg.group_col] if cfg.group_col and cfg.group_col in df.columns else df[cfg.id_col]
    u = unit_hash(key)
    h, v, c = float(s["holdout_fraction"]), float(s["val_fraction"]), float(s["cal_fraction"])
    roles = np.full(len(df), "fit", dtype=object)
    roles[u < h] = "holdout"
    roles[calib_mask & (u >= h) & (u < h + v)] = "val"
    roles[calib_mask & (u >= h + v) & (u < h + v + c)] = "cal"
    return roles


def _sklearn_roles(df: pd.DataFrame, cfg: FamilyConfig) -> np.ndarray:
    """Aayah's recipe: stratified 80/20, then 75/25 of the rest, both with the same seed."""
    from sklearn.model_selection import train_test_split

    seed = int(cfg.split.get("seed", 42))
    idx = np.arange(len(df))
    cls = true_class(df[cfg.target].to_numpy(), cfg.bucket_edges)
    temp, test = train_test_split(idx, test_size=0.2, random_state=seed, stratify=cls)
    train, val = train_test_split(temp, test_size=0.25, random_state=seed, stratify=cls[temp])
    roles = np.full(len(df), "fit", dtype=object)
    roles[test] = "holdout"
    half = len(val) // 2
    roles[val[:half]] = "val"
    roles[val[half:]] = "cal"
    return roles


def assign_roles(df: pd.DataFrame, cfg: FamilyConfig, as_of: int) -> np.ndarray:
    """Roles for a frame that holds the periods of one training window."""
    period = df[cfg.period_col].to_numpy()
    method = cfg.split.get("method", "hash")
    calibrate_on = cfg.split.get("calibrate_on", "newest" if cfg.period_kind == "year" else "all")
    calib_mask = (period == as_of) if calibrate_on == "newest" else np.ones(len(df), dtype=bool)
    roles = _hash_roles(df, cfg, calib_mask)
    if method == "sklearn_stratified":
        first = period == period.min() if len(df) else np.zeros(0, dtype=bool)
        base_period = int(cfg.split.get("base_period", 0))
        first = period == base_period
        if first.any():
            roles[first] = _sklearn_roles(df.loc[first].reset_index(drop=True), cfg)
    return roles
