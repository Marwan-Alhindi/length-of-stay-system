"""The bar to clear: the overall median, and the median per group (for example per diagnosis)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from los.evaluation.metrics import point_metrics


def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    parts = [df[c].astype(object).astype(str) for c in cols]
    key = parts[0]
    for p in parts[1:]:
        key = key + "|" + p
    return key


class MedianBaselines:
    """Fitted on training rows. Each group list falls back to the next one, then to the overall median."""

    def __init__(self, groups: list[list[str]], min_rows: int = 30):
        self.groups = [g for g in groups]
        self.min_rows = min_rows
        self.global_: float = 0.0
        self.tables_: list[pd.Series] = []

    def fit(self, df: pd.DataFrame, target: str) -> "MedianBaselines":
        self.global_ = float(df[target].median())
        self.tables_ = []
        for cols in self.groups:
            if not all(c in df.columns for c in cols):
                self.tables_.append(pd.Series(dtype="float64"))
                continue
            g = df.groupby(_key(df, cols))[target].agg(["median", "size"])
            self.tables_.append(g.loc[g["size"] >= self.min_rows, "median"])
        return self

    def predict_global(self, n: int) -> np.ndarray:
        return np.full(n, self.global_)

    def predict_group(self, df: pd.DataFrame) -> np.ndarray:
        out = np.full(len(df), np.nan)
        for cols, table in zip(self.groups, self.tables_):
            if table.empty or not all(c in df.columns for c in cols):
                continue
            guess = _key(df, cols).map(table).to_numpy(dtype="float64")
            out = np.where(np.isnan(out), guess, out)
        return np.where(np.isnan(out), self.global_, out)

    def evaluate(self, df: pd.DataFrame, target: str) -> dict:
        y = df[target].to_numpy()
        res = {"global_median": point_metrics(y, self.predict_global(len(df)))}
        if self.groups:
            res["group_median"] = point_metrics(y, self.predict_group(df))
        res["best"] = min(res, key=lambda k: res[k]["mae"])
        res["best_mae"] = res[res["best"]]["mae"]
        return res
