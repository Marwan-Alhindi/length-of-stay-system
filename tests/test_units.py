"""Small pieces, tested alone."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from los.config import _parse
from los.data import split
from los.data.validation import BatchRejected, validate_batch
from los.evaluation.baselines import MedianBaselines
from los.evaluation.gate import paired_bootstrap
from los.models.decision import DecisionLayer
from los.monitoring.drift import psi
from tests.conftest import make_period


def test_leakage_column_cannot_be_a_feature():
    raw = {"family": "x", "feature_sets": {"admission": {"categorical": ["dx", "disposition"], "numeric": []}},
           "forbidden_columns": ["disposition"]}
    with pytest.raises(ValueError, match="leakage"):
        _parse(raw)


def test_target_cannot_be_a_feature():
    raw = {"family": "x", "feature_sets": {"admission": {"categorical": [], "numeric": ["los_days"]}}}
    with pytest.raises(ValueError, match="target"):
        _parse(raw)


def test_feature_set_extends():
    raw = {"family": "x", "feature_sets": {"admission": {"categorical": ["a"], "numeric": ["n"]},
                                             "coded": {"extends": "admission", "categorical": ["b"]}}}
    cfg = _parse(raw)
    assert cfg.feature_set("coded").categorical == ["a", "b"]
    assert cfg.feature_set("coded").numeric == ["n"]


def test_hash_roles_are_stable_and_holdout_is_never_reused(toy):
    from los.config import get_config

    cfg = get_config("toy")
    df = make_period(2021)
    df["period"] = 2021
    first = split.assign_roles(df, cfg, as_of=2021)
    again = split.assign_roles(df.sample(frac=1.0, random_state=3), cfg, as_of=2021)
    assert (pd.Series(first, index=df["row_id"]).sort_index()
            == pd.Series(again, index=df.sample(frac=1.0, random_state=3)["row_id"]).sort_index()).all()
    share = (first == "holdout").mean()
    assert 0.22 < share < 0.28
    # the same rows are holdout whether this period is the newest one or an old one
    as_old = split.assign_roles(df, cfg, as_of=2022)
    assert ((first == "holdout") == (as_old == "holdout")).all()
    # calibration rows come from the newest period only
    assert set(as_old) == {"fit", "holdout"}
    assert {"val", "cal"} <= set(first)


def test_true_class_edges():
    assert split.true_class(np.array([0.5, 1, 1.5, 2, 3, 40]), [1, 2]).tolist() == [0, 0, 1, 1, 2, 2]


def test_decision_layer_buckets_and_probabilities():
    rng = np.random.default_rng(0)
    y = np.clip(np.round(rng.lognormal(1.0, 0.7, 5000)), 1, 60)
    pred = np.clip(y * rng.lognormal(0, 0.25, 5000), 0.2, 60)
    d = DecisionLayer([1, 2], ["a", "b", "c"], 7).fit(pred, y)
    assert d.thresholds_[0] < d.thresholds_[1]
    cls = d.classify(np.array([0.5, 1.7, 30.0]))
    assert cls[0] == 0 and cls[-1] == 2
    probs, p_long = d.probabilities(np.array([0.8, 2.0, 15.0]))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert p_long[0] < p_long[2] and p_long[2] > 0.8


def test_psi_small_for_same_and_large_for_shifted():
    same = psi(np.array([0.2, 0.3, 0.5]), np.array([0.21, 0.29, 0.5]))
    moved = psi(np.array([0.2, 0.3, 0.5]), np.array([0.6, 0.3, 0.1]))
    assert same < 0.01 and moved > 0.2


def test_paired_bootstrap_detects_a_clear_winner():
    rng = np.random.default_rng(1)
    champion = np.abs(rng.normal(3.0, 1.0, 4000))
    assert paired_bootstrap(champion - 0.3, champion, samples=100, rows=4000) > 0.99
    assert paired_bootstrap(champion + 0.3, champion, samples=100, rows=4000) < 0.01


def test_median_baseline_falls_back_to_global():
    fit = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 40, "y": [2.0] * 40 + [9.0] * 40})
    base = MedianBaselines([["g"]], min_rows=30).fit(fit, "y")
    out = base.predict_group(pd.DataFrame({"g": ["a", "b", "never_seen"]}))
    assert out.tolist() == [2.0, 9.0, base.global_]


def test_validation_accepts_good_and_rejects_bad(toy):
    from los.config import get_config

    cfg = get_config("toy")
    good = make_period(2030, n=300)
    clean = validate_batch(good, cfg)
    assert len(clean) == 300 and str(clean["dx"].dtype) == "category"

    bad_age = good.copy()
    bad_age.loc[0:4, "age"] = 400
    with pytest.raises(BatchRejected, match="age"):
        validate_batch(bad_age, cfg)

    bad_sex = good.copy()
    bad_sex["sex"] = bad_sex["sex"].astype(object)
    bad_sex.loc[0, "sex"] = "X"
    with pytest.raises(BatchRejected, match="sex"):
        validate_batch(bad_sex, cfg)

    with pytest.raises(BatchRejected, match="missing required columns"):
        validate_batch(good.drop(columns=["dx"]), cfg)

    too_long = good.copy()
    too_long.loc[0, "los_days"] = 999
    with pytest.raises(BatchRejected, match="los_days"):
        validate_batch(too_long, cfg)

    with pytest.raises(BatchRejected, match="target"):
        validate_batch(good.drop(columns=["los_days"]), cfg)


def test_decision_layer_respects_the_safety_limits():
    rng = np.random.default_rng(5)
    y = np.clip(np.round(rng.lognormal(1.0, 0.8, 20000)), 1, 60)
    pred = np.clip(y * rng.lognormal(0, 0.6, 20000), 0.2, 60)   # a noisy model
    cls = split.true_class(y, [1, 2])
    free = DecisionLayer([1, 2], ["a", "b", "c"], 7).fit(pred, y)
    danger_free = ((free.classify(pred) == 0) & (cls == 2)).mean()
    _, p_long = free.probabilities(pred)
    recall_free = (p_long[y >= 7] >= free.long_threshold_).mean()

    safe = DecisionLayer([1, 2], ["a", "b", "c"], 7).fit(pred, y, max_dangerous_rate=danger_free / 2,
                                                         min_long_recall=min(0.99, recall_free + 0.08))
    danger_safe = ((safe.classify(pred) == 0) & (cls == 2)).mean()
    _, p_long = safe.probabilities(pred)
    recall_safe = (p_long[y >= 7] >= safe.long_threshold_).mean()
    assert danger_safe <= danger_free / 2 + 1e-9       # fewer dangerous errors than the unconstrained fit
    assert recall_safe >= recall_free + 0.08 - 1e-9    # and more long stays caught
    assert safe.thresholds_[0] < safe.thresholds_[1]
