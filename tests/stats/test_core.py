"""Stats: hand-checkable cases plus calibration-in-simulation (FR-V2)."""

import numpy as np

from voxgate.stats import cluster_bootstrap_ci, holm, mde, sign_flip_pvalue, welch_pvalue


def test_sign_flip_is_calibrated_under_the_null():
    rng = np.random.default_rng(0)
    ps = [sign_flip_pvalue(rng.normal(0, 1, 60), n_perm=500, rng=rng) for _ in range(400)]
    assert 0.02 <= np.mean(np.array(ps) < 0.05) <= 0.09


def test_sign_flip_detects_a_real_shift():
    rng = np.random.default_rng(1)
    assert sign_flip_pvalue(rng.normal(0.5, 1, 60), rng=rng) < 0.01


def test_margin_is_respected():
    d = np.full(60, 100.0) + np.random.default_rng(2).normal(0, 5, 60)
    rng = np.random.default_rng(3)
    assert sign_flip_pvalue(d, margin=0.0, rng=rng) < 0.01
    assert sign_flip_pvalue(d, margin=150.0, rng=rng) > 0.5


def test_all_zero_deltas_never_block():
    assert sign_flip_pvalue(np.zeros(60), rng=np.random.default_rng(0)) == 1.0


def test_bootstrap_ci_covers_the_true_mean_about_95_percent():
    rng = np.random.default_rng(4)
    hits = 0
    for _ in range(300):
        lo, hi = cluster_bootstrap_ci(rng.normal(1.0, 2.0, 60), b=500, rng=rng)
        hits += lo <= 1.0 <= hi
    assert 0.90 <= hits / 300 <= 0.98


def test_holm_step_down():
    assert holm({"a": 0.01, "b": 0.02, "c": 0.06}, 0.05) == {"a": True, "b": True, "c": False}
    assert holm({"a": 0.03, "b": 0.001}, 0.05) == {"a": True, "b": True}
    assert not any(holm({"a": 0.2, "b": 0.06}, 0.05).values())


def test_welch_direction():
    a, c = np.zeros(100), np.r_[np.ones(50), np.zeros(50)]
    assert welch_pvalue(a, c) < 0.001
    assert welch_pvalue(c, a) > 0.99


def test_mde_shrinks_with_n():
    rng = np.random.default_rng(5)
    assert mde(rng.normal(0, 1, 240)) < mde(rng.normal(0, 1, 60))
