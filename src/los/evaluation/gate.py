"""The promotion gate: the checks a challenger must pass before it may replace the champion.

Both models are scored on the same rows that neither has trained on. Every check is recorded
with the numbers behind it, so "why was this version rejected" always has an answer.
"""
from __future__ import annotations

import math
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from los.config import FamilyConfig
from los.evaluation.baselines import MedianBaselines
from los.models import fit as F
from los.models.bundle import LOSModel
from los.models.datasets import Frames


@dataclass
class Check:
    name: str
    passed: bool
    champion_value: float | None = None
    challenger_value: float | None = None
    threshold: str = ""
    detail: str = ""


@dataclass
class GateDecision:
    passed: bool
    checks: list[Check]
    fresh_rows: int
    bootstrap: bool          # true when there was no champion to compare with
    challenger_metrics: dict
    champion_metrics: dict

    def failed(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "bootstrap": self.bootstrap, "fresh_rows": self.fresh_rows,
                "checks": [asdict(c) for c in self.checks]}


def paired_bootstrap(ae_challenger: np.ndarray, ae_champion: np.ndarray, samples: int, rows: int, seed: int = 7) -> float:
    """Share of bootstrap resamples in which the challenger's MAE is lower than the champion's."""
    d = np.asarray(ae_challenger, dtype="float64") - np.asarray(ae_champion, dtype="float64")
    rng = np.random.default_rng(seed)
    if len(d) > rows:
        d = d[rng.choice(len(d), size=rows, replace=False)]
    n = len(d)
    wins = 0
    for _ in range(samples):
        wins += d[rng.integers(0, n, size=n)].mean() < 0
    return float(wins) / samples


def _technical(challenger: LOSModel, champion: LOSModel | None, sample: pd.DataFrame, g: dict) -> Check:
    problems = []
    first = challenger.predict(sample)
    again = challenger.predict(sample)
    if not np.allclose(first["predicted_days"], again["predicted_days"]):
        problems.append("predictions are not repeatable")
    with tempfile.TemporaryDirectory() as tmp:
        path = challenger.save(Path(tmp) / "bundle.joblib")
        reloaded = LOSModel.load(path).predict(sample)
    if not np.allclose(first["predicted_days"], reloaded["predicted_days"], atol=1e-6):
        problems.append("the saved bundle predicts differently after loading")
    times = []
    for i in range(min(40, len(sample))):
        row = sample.iloc[[i]]
        t0 = time.perf_counter()
        challenger.predict(row)
        times.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(times, 95)) if times else 0.0
    if p95 > float(g["latency_ms_p95"]):
        problems.append(f"single prediction p95 {p95:.1f} ms")
    if champion is not None and set(champion.input_columns) != set(challenger.input_columns):
        problems.append("input columns differ from the champion")
    if first[["predicted_days", "low", "high"]].isna().any().any():
        problems.append("missing values in the output")
    return Check("technically_sound", not problems, None, p95, f"p95 under {g['latency_ms_p95']} ms, repeatable, reloadable, same inputs",
                 "; ".join(problems) or f"p95 {p95:.1f} ms")


def run_gate(cfg: FamilyConfig, challenger: LOSModel, champion: LOSModel | None, frames: Frames) -> GateDecision:
    g = cfg.gate
    fresh, locked = frames.fresh, frames.locked
    y = fresh[cfg.target].to_numpy(dtype="float64")
    known = ~fresh["censored"].fillna(0).astype(bool).to_numpy() if "censored" in fresh.columns else np.ones(len(fresh), bool)
    checks: list[Check] = []

    n_fresh = int(len(fresh))
    checks.append(Check("enough_fresh_rows", n_fresh >= int(g["min_fresh_rows"]), None, n_fresh,
                        f"at least {g['min_fresh_rows']} unseen rows"))

    pred_c = challenger.predict(fresh)
    m_c = F.M.evaluate(y, pred_c, cfg, fresh, ~known)
    m_ch: dict = {}

    if champion is not None:
        pred_ch = champion.predict(fresh)
        m_ch = F.M.evaluate(y, pred_ch, cfg, fresh, ~known)
        need = m_ch["mae"] * (1 - float(g["min_improvement"]))
        win_share = paired_bootstrap(np.abs(pred_c["predicted_days"].to_numpy() - y)[known],
                                     np.abs(pred_ch["predicted_days"].to_numpy() - y)[known],
                                     int(g["bootstrap_samples"]), int(g["bootstrap_rows"]))
        ok = m_c["mae"] <= need and win_share >= float(g["bootstrap_confidence"])
        checks.append(Check("better_on_main_metric", ok, m_ch["mae"], m_c["mae"],
                            f"MAE at least {g['min_improvement']:.0%} lower, and lower in {g['bootstrap_confidence']:.0%} of bootstrap resamples",
                            f"needed MAE <= {need:.4f}; challenger lower in {win_share:.1%} of resamples"))

        # "Not worse" means not worse beyond noise: the configured tolerance, or two standard errors
        # of the champion's own number when the sample is small, whichever is larger.
        n_known = max(1, int(known.sum()))
        n_long = max(1, int((y >= cfg.long_stay_days).sum()))
        p_d = max(m_ch["dangerous_error_rate"], 1.0 / n_known)
        tol_f1 = max(float(g["guard_tolerance"]), 1.0 / math.sqrt(n_known))
        tol_d = max(float(g["dangerous_tolerance"]), 2 * math.sqrt(p_d * (1 - p_d) / n_known))
        guards = [("macro_f1", m_c["macro_f1"] >= m_ch["macro_f1"] - tol_f1, tol_f1),
                  ("dangerous_error_rate", m_c["dangerous_error_rate"] <= m_ch["dangerous_error_rate"] + tol_d, tol_d)]
        if m_c["long_stay_recall"] == m_c["long_stay_recall"] and m_ch["long_stay_recall"] == m_ch["long_stay_recall"]:
            r = m_ch["long_stay_recall"]
            tol_r = max(float(g["guard_tolerance"]), 2 * math.sqrt(max(r * (1 - r), 1e-6) / n_long))
            guards.append(("long_stay_recall", m_c["long_stay_recall"] >= m_ch["long_stay_recall"] - tol_r, tol_r))
            # recall alone could be bought by flagging everyone, so precision is guarded too
            pr = m_ch["long_stay_precision"]
            n_flag = max(1, int(round(m_ch["long_stay_recall"] * n_long / max(pr, 1e-6))))
            tol_p = max(float(g["guard_tolerance"]), 2 * math.sqrt(max(pr * (1 - pr), 1e-6) / n_flag))
            guards.append(("long_stay_precision", m_c["long_stay_precision"] >= pr - tol_p, tol_p))
        bad = [n for n, good, _ in guards if not good]
        checks.append(Check("no_harm_on_guard_metrics", not bad, m_ch["macro_f1"], m_c["macro_f1"],
                            "macro-F1, long-stay recall and precision, and dangerous errors not worse than the champion beyond noise",
                            "; ".join(f"{n}: champion {m_ch[n]:.4f}, challenger {m_c[n]:.4f} (allowed {t:.4f})" for n, _, t in guards)
                            + ("" if not bad else f" | worse on: {', '.join(bad)}")))

        worst_name, worst_ratio = "", 0.0
        for col, levels in m_c["subgroups"].items():
            for level, stat in levels.items():
                ref = m_ch["subgroups"].get(col, {}).get(level)
                if ref and stat["n"] >= int(g["subgroup_min_rows"]) and ref["mae"] > 0:
                    ratio = stat["mae"] / ref["mae"] - 1
                    if ratio > worst_ratio:
                        worst_name, worst_ratio = f"{col}={level}", ratio
        checks.append(Check("no_subgroup_left_behind", worst_ratio <= float(g["subgroup_max_worse"]), None, worst_ratio,
                            f"no group more than {g['subgroup_max_worse']:.0%} worse",
                            f"worst: {worst_name} ({worst_ratio:+.1%})" if worst_name else "no group got worse"))

    cov = m_c["coverage"]
    checks.append(Check("honest_range", float(g["coverage_min"]) <= cov <= float(g["coverage_max"]), m_ch.get("coverage"), cov,
                        f"coverage between {g['coverage_min']:.0%} and {g['coverage_max']:.0%}"))

    if champion is not None and len(locked) >= int(g["min_fresh_rows"]):
        yl = locked[cfg.target].to_numpy(dtype="float64")
        mae_c = float(np.abs(challenger.predict(locked, with_probabilities=False)["predicted_days"].to_numpy() - yl).mean())
        mae_ch = float(np.abs(champion.predict(locked, with_probabilities=False)["predicted_days"].to_numpy() - yl).mean())
        checks.append(Check("does_not_forget", mae_c <= mae_ch * (1 + float(g["forget_tolerance"])), mae_ch, mae_c,
                            f"MAE on {len(locked):,} older locked rows not more than {g['forget_tolerance']:.0%} worse"))

    base = MedianBaselines(cfg.baseline_groups).fit(frames.fit, cfg.target).evaluate(fresh[known], cfg.target)
    checks.append(Check("beats_the_baselines", m_c["mae"] < base["best_mae"], base["best_mae"], m_c["mae"],
                        "MAE lower than the best simple baseline", f"best baseline: {base['best']}"))

    checks.append(_technical(challenger, champion, fresh.head(60), g))

    for c in checks:  # plain Python types only: these go into JSON columns
        c.passed = bool(c.passed)
        c.champion_value = None if c.champion_value is None else float(c.champion_value)
        c.challenger_value = None if c.challenger_value is None else float(c.challenger_value)
    return GateDecision(all(c.passed for c in checks), checks, n_fresh, champion is None, m_c, m_ch)
