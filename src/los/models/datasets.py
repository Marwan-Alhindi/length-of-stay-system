"""Builds the frames one training run needs from the Parquet store.

fit, val, cal   used to build the model (see los.data.split)
fresh           holdout rows of the periods the champion has never seen: the gate's main test
locked          holdout rows of older periods: the "does not forget" test
future          all rows of the next period, when it exists: an honest look ahead, for reports only
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals

from los.config import FamilyConfig
from los.data import split, store


@dataclass
class Frames:
    as_of: int
    periods: list[int]
    fit: pd.DataFrame
    val: pd.DataFrame
    cal: pd.DataFrame
    fresh: pd.DataFrame
    locked: pd.DataFrame
    future: pd.DataFrame | None
    snapshot: dict
    counts: dict = field(default_factory=dict)


def concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """pd.concat that keeps categorical columns categorical (their level lists differ per period)."""
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame()
    if len(frames) == 1:
        return frames[0].reset_index(drop=True)
    cat_cols = [c for c in frames[0].columns if any(isinstance(f[c].dtype, pd.CategoricalDtype) for f in frames if c in f)]
    plain = pd.concat([f.drop(columns=[c for c in cat_cols if c in f]) for f in frames], ignore_index=True)
    for c in cat_cols:
        plain[c] = union_categoricals([_object_levels(f[c]) for f in frames], ignore_order=True)
    return plain[[c for c in frames[0].columns]]


def _object_levels(s: pd.Series) -> pd.Categorical:
    """The same categorical with its level list stored as plain objects.

    A column that is entirely missing in one period comes back from Parquet with an empty level
    list of a different dtype, and pandas refuses to union level lists of different dtypes.
    """
    if not isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype("category")
    levels = pd.Index([str(x) for x in s.cat.categories], dtype=object)
    return pd.Categorical.from_codes(s.cat.codes.to_numpy(), categories=levels)


def needed_columns(cfg: FamilyConfig, feature_set: str | None = None) -> list[str]:
    fs = cfg.feature_set(feature_set)
    cols = [cfg.id_col, cfg.period_col, cfg.target, *fs.raw_columns, *cfg.subgroups, "censored"]
    for g in cfg.baseline_groups:
        cols.extend(g)
    if cfg.group_col:
        cols.append(cfg.group_col)
    return list(dict.fromkeys(cols))


def _take(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.iloc[np.sort(rng.choice(len(df), size=n, replace=False))]


def build_frames(cfg: FamilyConfig, as_of: int | None = None, feature_set: str | None = None,
                 champion_as_of: int | None = None, with_future: bool = True, log=print) -> Frames:
    available = store.list_periods(cfg.family)
    if not available:
        raise RuntimeError(f"no data in the store for family {cfg.family!r}")
    as_of = max(available) if as_of is None else int(as_of)
    window = split.window_periods(cfg, available, as_of)
    cols = needed_columns(cfg, feature_set)
    t = cfg.training
    rng = np.random.default_rng(int(t["seed"]))
    fit_cap = max(1, int(t["max_fit_rows"]) // len(window))
    eval_cap = int(t["max_eval_rows"])
    # "fresh" periods are the ones newer than what the champion was trained on
    fresh_periods = [p for p in window if p > champion_as_of] if champion_as_of is not None else [as_of]
    if not fresh_periods:
        fresh_periods = [as_of]

    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in ("fit", "val", "cal", "fresh", "locked")}
    counts = {"rows_available": 0}
    for p in window:
        df = store.load(cfg.family, [p], cols)
        if "censored" in df.columns and df["censored"].isna().all():
            df = df.drop(columns=["censored"])
        counts["rows_available"] += len(df)
        roles = split.assign_roles(df, cfg, as_of)
        parts["fit"].append(_take(df[roles == "fit"], fit_cap, rng))
        parts["val"].append(_take(df[roles == "val"], eval_cap, rng))
        parts["cal"].append(_take(df[roles == "cal"], eval_cap, rng))
        target = "fresh" if p in fresh_periods else "locked"
        parts[target].append(_take(df[roles == "holdout"], eval_cap, rng))
        del df
    frames = {k: concat(v) for k, v in parts.items()}
    for k in ("fresh", "locked", "val", "cal"):
        frames[k] = _take(frames[k], eval_cap, rng).reset_index(drop=True) if len(frames[k]) else frames[k]

    future = None
    later = [p for p in available if p > as_of]
    if with_future and later and cfg.period_kind == "year":
        future = _take(store.load(cfg.family, [min(later)], cols), eval_cap, rng).reset_index(drop=True)

    counts.update({k: int(len(v)) for k, v in frames.items()})
    counts["future"] = 0 if future is None else int(len(future))
    if len(frames["fit"]) == 0 or len(frames["val"]) == 0 or len(frames["cal"]) == 0:
        raise RuntimeError(f"{cfg.family} as of {as_of}: not enough rows to train (counts {counts})")
    return Frames(as_of=as_of, periods=window, fit=frames["fit"], val=frames["val"], cal=frames["cal"],
                  fresh=frames["fresh"], locked=frames["locked"], future=future,
                  snapshot=store.snapshot(cfg.family, window), counts=counts)
