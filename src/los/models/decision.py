"""The decision layer: turns predicted days into a bucket, bucket probabilities and a long-stay flag.

Bucket cut points are tuned on calibration rows to maximise macro-F1 (the idea of Aayah's
second model). Probabilities come from the spread of past errors: for predictions of a
similar size we look at how far off the model was and ask where the true stay would land.

Safety comes first. When a champion exists, the new cut points must not produce more dangerous
errors than the champion does on the same rows, and the long-stay flag must catch at least as
many long stays. Accuracy is maximised inside those limits, never by trading safety away.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from los.data.split import true_class


class DecisionLayer:
    def __init__(self, edges: list[float], labels: list[str], long_stay_days: float, n_bins: int = 10,
                 n_residual_points: int = 101):
        self.edges = [float(e) for e in edges]
        self.labels = list(labels)
        self.long_stay_days = float(long_stay_days)
        self.n_bins = n_bins
        self.n_residual_points = n_residual_points
        self.thresholds_: np.ndarray = np.asarray(self.edges, dtype="float64") + 0.5
        self.bin_edges_: np.ndarray = np.array([])
        self.residuals_: np.ndarray = np.zeros((1, n_residual_points))
        self.long_threshold_: float = 0.5

    # ---- buckets
    def classify(self, pred_days: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.thresholds_, np.asarray(pred_days, dtype="float64"), side="right")

    def _tune_thresholds(self, pred: np.ndarray, cls: np.ndarray, max_dangerous_rate: float | None = None) -> None:
        k = len(self.edges)
        thr = np.asarray(self.edges, dtype="float64") + 0.5
        n_classes = k + 1

        # A dangerous error is "predicted the shortest bucket, truth was the longest". Only the first
        # cut point decides it, and raising that cut point can only add such errors. So a limit on
        # the dangerous rate is simply an upper bound on the first cut point.
        first_max = np.inf
        if max_dangerous_rate is not None:
            longest = np.sort(pred[cls == n_classes - 1])
            allowed = int(np.floor(max_dangerous_rate * len(pred)))
            if allowed < len(longest):
                first_max = float(longest[allowed])  # at most `allowed` longest-bucket rows fall below it
        thr[0] = min(thr[0], first_max)
        for j in range(1, k):
            thr[j] = max(thr[j], thr[j - 1] + 1e-3)

        def score(t):
            return f1_score(cls, np.searchsorted(np.sort(t), pred, side="right"), average="macro",
                            labels=list(range(n_classes)), zero_division=0)

        best = score(thr)
        for _ in range(4):  # coordinate ascent: move one cut point at a time
            improved = False
            for j in range(k):
                lo = self.edges[j] - 0.6 if j == 0 else thr[j - 1] + 1e-3
                hi = self.edges[j] + 3.0 if j == k - 1 else thr[j + 1] - 1e-3
                if j == 0:
                    hi = min(hi, first_max)
                if hi <= max(lo, 0.05):
                    continue
                for cand in np.linspace(max(lo, 0.05), hi, 61):
                    trial = thr.copy()
                    trial[j] = cand
                    s = score(trial)
                    if s > best + 1e-6:
                        best, thr, improved = s, trial, True
            if not improved:
                break
        self.thresholds_ = np.sort(thr)

    # ---- probabilities
    def _bin(self, pred: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.bin_edges_, pred, side="right")

    def _simulate(self, pred: np.ndarray) -> np.ndarray:
        """Plausible true stays for each prediction: shape (n, n_residual_points)."""
        z = np.log1p(np.clip(pred, 0, None))[:, None] + self.residuals_[self._bin(pred)]
        return np.expm1(z)

    def probabilities(self, pred_days: np.ndarray, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        """(bucket probabilities of shape (n, n_buckets), probability of a long stay)."""
        pred = np.asarray(pred_days, dtype="float64")
        n_classes = len(self.edges) + 1
        probs = np.empty((len(pred), n_classes), dtype="float32")
        p_long = np.empty(len(pred), dtype="float32")
        edges = np.asarray(self.edges, dtype="float64")
        for start in range(0, len(pred), chunk):
            sim = self._simulate(pred[start:start + chunk])
            cls = np.searchsorted(edges, np.round(sim), side="left")
            for c in range(n_classes):
                probs[start:start + chunk, c] = (cls == c).mean(axis=1)
            p_long[start:start + chunk] = (np.round(sim) >= self.long_stay_days).mean(axis=1)
        return probs, p_long

    # ---- fitting
    def fit(self, pred_days: np.ndarray, y: np.ndarray, seed: int = 42, max_dangerous_rate: float | None = None,
            min_long_recall: float | None = None) -> "DecisionLayer":
        """max_dangerous_rate and min_long_recall are the safety limits (normally the champion's own numbers)."""
        pred = np.asarray(pred_days, dtype="float64")
        y = np.asarray(y, dtype="float64")
        cls = true_class(y, self.edges)
        rng = np.random.default_rng(seed)
        take = rng.choice(len(pred), size=min(len(pred), 200_000), replace=False)
        self._tune_thresholds(pred[take], cls[take], max_dangerous_rate)

        qs = np.quantile(pred, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        self.bin_edges_ = np.unique(qs)
        b = self._bin(pred)
        resid = np.log1p(y) - np.log1p(np.clip(pred, 0, None))
        grid = np.linspace(0.005, 0.995, self.n_residual_points)
        table = np.zeros((len(self.bin_edges_) + 1, self.n_residual_points))
        overall = np.quantile(resid, grid)
        for i in range(len(table)):
            r = resid[b == i]
            table[i] = np.quantile(r, grid) if len(r) >= 30 else overall
        self.residuals_ = table

        # long-stay flag: the probability cut-off with the best F1 on the calibration rows
        _, p_long = self.probabilities(pred[take])
        is_long = y[take] >= self.long_stay_days
        best_f1, best_t = -1.0, 0.5
        if is_long.any():
            grid = np.linspace(0.02, 0.95, 63)
            recall = np.array([(p_long[is_long] >= t).mean() for t in grid])
            feasible = recall >= min_long_recall if min_long_recall is not None else np.ones(len(grid), dtype=bool)
            if not feasible.any():          # the limit cannot be met: flag as many long stays as this model can
                feasible = recall >= recall.max()
            for t in grid[feasible]:
                f = f1_score(is_long, p_long >= t, average="binary", zero_division=0)
                if f > best_f1:
                    best_f1, best_t = f, float(t)
        self.long_threshold_ = best_t
        return self
