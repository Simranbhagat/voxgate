"""The statistics behind the gate. Ported in spirit from evalgate's stats module.

Unit of resampling = scenario. Trials of one scenario are correlated (a hard scenario fails for
both systems), so we first average trials within each scenario, pair baseline and candidate by
scenario, and only then resample or permute. Treating 60 × 5 trials as 300 independent points
gives intervals that are too narrow and too many false alarms (see `welch_pvalue`, kept as the
i.i.d. baseline the validation compares against).
"""

from __future__ import annotations

import math

import numpy as np


def paired_deltas(base: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Per-scenario candidate − baseline, dropping scenarios where either side is undefined."""
    d = cand - base
    return d[~np.isnan(d)]


def cluster_bootstrap_ci(
    d: np.ndarray, *, b: int = 2000, alpha: float = 0.05, rng: np.random.Generator
) -> tuple[float, float]:
    """Percentile CI for the mean scenario-level delta, resampling scenarios with replacement."""
    if len(d) == 0:
        return (math.nan, math.nan)
    idx = rng.integers(0, len(d), size=(b, len(d)))
    boot = d[idx].mean(axis=1)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def sign_flip_pvalue(
    d: np.ndarray, *, margin: float = 0.0, n_perm: int = 4000, rng: np.random.Generator
) -> float:
    """One-sided p-value for H0: mean delta ≤ margin, against 'worse by more than margin'.

    `d` must be oriented so that positive = worse. Under H0 each scenario's (delta − margin) is
    symmetric about 0, so its sign is exchangeable: flip signs at random and see how often the
    flipped mean is at least the observed one.
    """
    x = d - margin
    if len(x) == 0 or np.allclose(x, 0):
        return 1.0
    obs = x.mean()
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(x)))
    null = (signs * x).mean(axis=1)
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))


def welch_pvalue(base: np.ndarray, cand: np.ndarray) -> float:
    """One-sided Welch t-test, cand > base, treating every trial as independent (the i.i.d.
    mistake). Normal approximation; fine at n ≈ 300."""
    a, c = base[~np.isnan(base)], cand[~np.isnan(cand)]
    if len(a) < 2 or len(c) < 2:
        return 1.0
    va, vc = a.var(ddof=1) / len(a), c.var(ddof=1) / len(c)
    if va + vc == 0:
        return 1.0 if c.mean() <= a.mean() else 0.0
    z = (c.mean() - a.mean()) / math.sqrt(va + vc)
    return 0.5 * math.erfc(z / math.sqrt(2))


def mde(d: np.ndarray, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true mean delta this suite detects with `power` (one-sided, normal approx)."""
    if len(d) < 2:
        return math.inf
    z_a, z_b = 1.6448536269514722, {0.8: 0.8416212335729143, 0.9: 1.2815515655446004}[power]
    return float((z_a + z_b) * d.std(ddof=1) / math.sqrt(len(d)))


def holm(pvalues: dict[str, float], alpha: float) -> dict[str, bool]:
    """Holm–Bonferroni step-down: which hypotheses to reject at family-wise error `alpha`.

    Gating on six metrics at 5% each would raise a false alarm on ~26% of no-change PRs."""
    order = sorted(pvalues, key=pvalues.get)
    reject: dict[str, bool] = {k: False for k in pvalues}
    for i, k in enumerate(order):
        if pvalues[k] > alpha / (len(order) - i):
            break
        reject[k] = True
    return reject
