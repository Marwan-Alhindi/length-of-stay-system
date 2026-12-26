"""Turns a canonical frame into the model matrix. Fitted on training data only.

Categorical columns keep a fixed list of levels learned at fit time, so a category always
maps to the same internal code at training and at prediction time. A level never seen in
training becomes a missing value, which tree models handle natively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los.config import FeatureSet
from los.features import derived


class Preprocessor:
    def __init__(self, feature_set: FeatureSet, forbidden: list[str], max_levels: int = 4000, min_count: int = 20):
        leaked = sorted(set(feature_set.raw_columns) & set(forbidden))
        if leaked:
            raise ValueError(f"leakage: forbidden columns requested as features: {leaked}")
        self.feature_set_name = feature_set.name
        self.categorical = list(feature_set.categorical)
        self.raw_numeric = list(feature_set.numeric)
        self.derive = feature_set.derive
        self.max_levels = max_levels
        self.min_count = min_count
        self.categories_: dict[str, list[str]] = {}
        self.numeric_: list[str] = []

    @property
    def raw_columns(self) -> list[str]:
        return [*self.categorical, *self.raw_numeric]

    @property
    def feature_names(self) -> list[str]:
        return [*self.categorical, *self.numeric_]

    def _as_text(self, s: pd.Series) -> pd.Series:
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        if pd.api.types.is_numeric_dtype(s.dtype):
            # 3.0 and 3 are the same level
            f = pd.to_numeric(s, errors="coerce")
            whole = f.notna() & (f == f.round())
            out = f.astype(object).astype("string")
            out[whole] = f[whole].astype("int64").astype("string")
            return out
        return s.astype("string").str.strip()

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        missing = [c for c in self.raw_columns if c not in df.columns]
        if missing:
            raise ValueError(f"training frame is missing feature columns: {missing}")
        _, derived_cols = derived.apply(self.derive, df.head(50)[self.raw_columns])
        self.numeric_ = [*self.raw_numeric, *derived_cols]
        for c in self.categorical:
            counts = self._as_text(df[c]).value_counts(dropna=True)
            counts = counts[counts >= self.min_count].head(self.max_levels)
            self.categories_[c] = sorted(counts.index.tolist())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.raw_columns if c not in df.columns]
        if missing:
            raise ValueError(f"input is missing feature columns: {missing}")
        base = df[self.raw_columns]
        base, _ = derived.apply(self.derive, base)
        cols: dict[str, pd.Series] = {}
        for c in self.categorical:
            text = self._as_text(base[c])
            cols[c] = pd.Categorical(text.where(text.isin(self.categories_[c])), categories=self.categories_[c])
        for c in self.numeric_:
            cols[c] = pd.to_numeric(base[c], errors="coerce").astype("float32").to_numpy()
        return pd.DataFrame(cols, index=df.index)[self.feature_names]

    def unknown_levels(self, df: pd.DataFrame) -> dict[str, list[str]]:
        """Categorical values in df that the model has never seen (they will be treated as missing)."""
        out = {}
        for c in self.categorical:
            if c in df.columns:
                vals = self._as_text(df[c]).dropna().unique().tolist()
                unseen = sorted(set(vals) - set(self.categories_[c]))
                if unseen:
                    out[c] = unseen[:20]
        return out


def reference_profile(X: pd.DataFrame, max_levels: int = 30) -> dict:
    """Compact summary of the training distribution of every feature, stored in the model for drift checks."""
    profile: dict[str, dict] = {}
    for c in X.columns:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            shares = s.astype(object).fillna("__missing__").value_counts(normalize=True)
            top = shares.head(max_levels)
            profile[c] = {"kind": "categorical", "levels": {str(k): float(v) for k, v in top.items()},
                          "other": float(max(0.0, 1.0 - top.sum()))}
        else:
            v = s.to_numpy(dtype="float64")
            ok = v[~np.isnan(v)]
            if len(ok) == 0:
                profile[c] = {"kind": "numeric", "edges": [], "shares": [], "missing": 1.0}
                continue
            edges = np.unique(np.quantile(ok, np.linspace(0.1, 0.9, 9)))
            idx = np.searchsorted(edges, ok, side="right")
            shares = np.bincount(idx, minlength=len(edges) + 1) / len(v)
            profile[c] = {"kind": "numeric", "edges": [float(e) for e in edges],
                          "shares": [float(x) for x in shares], "missing": float(np.isnan(v).mean())}
    return profile
