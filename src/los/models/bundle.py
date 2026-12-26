"""The model bundle: everything needed to turn a raw record into a prediction, in one object.

preprocessor -> point model (days) -> two quantile models (range) -> conformal adjustment
-> decision layer (bucket, probabilities, long-stay flag).
One file on disk (joblib), one version in the registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from los.features.preprocess import Preprocessor
from los.models.decision import DecisionLayer
from los.models.gbm import FittedModel, from_log


@dataclass
class LOSModel:
    family: str
    feature_set: str
    preprocessor: Preprocessor
    point: FittedModel
    q_low: FittedModel
    q_high: FittedModel
    conformal_delta: float          # added to both sides of the range, on the log scale
    decision: DecisionLayer
    target_cap: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def input_columns(self) -> list[str]:
        return self.preprocessor.raw_columns

    def predict(self, df: pd.DataFrame, with_probabilities: bool = True) -> pd.DataFrame:
        X = self.preprocessor.transform(df)
        days = from_log(self.point.predict_log(X), self.target_cap)
        low = from_log(self.q_low.predict_log(X) - self.conformal_delta, self.target_cap)
        high = from_log(self.q_high.predict_log(X) + self.conformal_delta, self.target_cap)
        low, high = np.minimum(low, days), np.maximum(high, days)
        idx = self.decision.classify(days)
        out = pd.DataFrame({"predicted_days": days, "low": low, "high": high, "bucket_index": idx,
                            "bucket": np.asarray(self.decision.labels, dtype=object)[idx]}, index=df.index)
        if with_probabilities:
            probs, p_long = self.decision.probabilities(days)
            for i, label in enumerate(self.decision.labels):
                out[f"p_{i}"] = probs[:, i]
            out["p_long_stay"] = p_long
            out["long_stay"] = p_long >= self.decision.long_threshold_
        return out

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: Path) -> "LOSModel":
        model = joblib.load(path)
        if not isinstance(model, LOSModel):
            raise TypeError(f"{path} is not a LOSModel bundle")
        return model
