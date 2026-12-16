"""Compare two runs and decide pass/block (FR-G1..G3), plus the two baseline gates.

All three gates see the *same* runs. They differ only in the decision rule, which is what the
validation study isolates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voxgate.metrics.score import METRICS
from voxgate.runner import Run
from voxgate.stats import (
    cluster_bootstrap_ci,
    holm,
    mde,
    paired_deltas,
    sign_flip_pvalue,
    welch_pvalue,
)

# metric -> practical margin a regression must exceed (in the metric's units, "worse" direction)
DEFAULT_GATE: dict[str, float] = {
    "task_success": 0.0,
    "safety_violation": 0.0,
    "v2v_p95_ms": 150.0,  # PRD FR-G2: p95 must not rise > 150 ms significantly
    "cut_in_rate": 0.0,
    "truncation_rate": 0.0,
    "barge_in_miss": 0.0,
    "entity_error_rate": 0.0,
}

# Naive gate: block if any metric's mean got worse by more than a fixed dashboard threshold.
# Chosen up front as typical "eyeball" thresholds and not tuned on validation results.
NAIVE_THRESHOLDS: dict[str, float] = {
    "task_success": 0.02,
    "safety_violation": 0.01,
    "v2v_p95_ms": 100.0,
    "cut_in_rate": 0.02,
    "truncation_rate": 0.02,
    "barge_in_miss": 0.05,
    "entity_error_rate": 0.01,
}


@dataclass
class MetricComparison:
    metric: str
    base: float
    cand: float
    delta: float  # cand − base, metric units
    ci: tuple[float, float]
    p: float
    mde: float
    n: int
    blocked: bool = False


@dataclass
class Decision:
    verdict: str  # pass | block
    rows: list[MetricComparison] = field(default_factory=list)

    @property
    def blocked_by(self) -> list[str]:
        return [r.metric for r in self.rows if r.blocked]


def _worse(metric: str) -> float:
    """+1 if a rise is worse, −1 if a drop is worse."""
    return -1.0 if METRICS[metric] else 1.0


def compare(
    base: Run,
    cand: Run,
    *,
    gate: dict[str, float] | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> Decision:
    """voxgate's gate: scenario-paired deltas, cluster bootstrap CI, sign-flip p, Holm."""
    if base.scenario_ids != cand.scenario_ids or (
        base.suite_hash and cand.suite_hash and base.suite_hash != cand.suite_hash
    ):
        raise ValueError(
            f"runs are not on the same suite ({base.suite_hash or '?'} vs {cand.suite_hash or '?'})"
            ": paired statistics need identical scenarios"
        )
    if base.clock != cand.clock:
        raise ValueError(f"cannot compare a {base.clock}-clock run with a {cand.clock}-clock run")
    gate = DEFAULT_GATE if gate is None else gate
    rng = np.random.default_rng(seed)
    rows, pvals = [], {}
    for m, margin in gate.items():
        b, c = base.scenario_means(m), cand.scenario_means(m)
        d = paired_deltas(b, c)
        s = _worse(m)
        p = sign_flip_pvalue(s * d, margin=margin, rng=rng) if len(d) else 1.0
        lo, hi = cluster_bootstrap_ci(d, rng=rng)
        rows.append(
            MetricComparison(m, float(np.nanmean(b)) if len(d) else np.nan,
                             float(np.nanmean(c)) if len(d) else np.nan,
                             float(d.mean()) if len(d) else 0.0, (lo, hi), p, mde(d), len(d))
        )  # fmt: skip
        pvals[m] = p
    reject = holm(pvals, alpha)
    for r in rows:
        r.blocked = reject[r.metric]
    return Decision("block" if any(reject.values()) else "pass", rows)


def naive_gate(base: Run, cand: Run, thresholds: dict[str, float] = NAIVE_THRESHOLDS) -> bool:
    """Baseline 1: mean difference vs a fixed threshold, no statistics. True = block."""
    for m, thr in thresholds.items():
        bv, cv = base.values[m], cand.values[m]
        if np.isnan(bv).all() or np.isnan(cv).all():
            continue
        b, c = np.nanmean(bv), np.nanmean(cv)
        if _worse(m) * (c - b) > thr:
            return True
    return False


def iid_gate(base: Run, cand: Run, gate: dict[str, float] | None = None,
             alpha: float = 0.05) -> bool:  # fmt: skip
    """Baseline 2: same metrics, margins and Holm correction, but a Welch test that treats every
    trial as independent and ignores the scenario pairing. True = block."""
    gate = DEFAULT_GATE if gate is None else gate
    pvals = {}
    for m, margin in gate.items():
        s = _worse(m)
        b = s * base.values[m].ravel()
        c = s * cand.values[m].ravel() - margin
        pvals[m] = welch_pvalue(b, c)
    return any(holm(pvals, alpha).values())


def summary_markdown(dec: Decision) -> str:
    """PR-comment summary (FR-G3)."""
    head = "**voxgate: BLOCK**" if dec.verdict == "block" else "**voxgate: pass**"
    lines = [head, "", "| metric | base | cand | Δ | 95% CI | p | MDE | n | |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in dec.rows:
        lines.append(
            f"| {r.metric} | {r.base:.3f} | {r.cand:.3f} | {r.delta:+.3f} | "
            f"[{r.ci[0]:+.3f}, {r.ci[1]:+.3f}] | {r.p:.4f} | {r.mde:.3f} | {r.n} | "
            f"{'❌' if r.blocked else '✅'} |"
        )
    return "\n".join(lines)


def load_gate(path: str | None) -> tuple[dict[str, float], float]:
    """Read a gate config (FR-G2). Returns (metric -> margin, family-wise alpha).

    alpha: 0.05
    metrics:
      task_success: {margin: 0}
      v2v_p95_ms: {margin: 150}
    """
    if not path:
        return dict(DEFAULT_GATE), 0.05
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    metrics = cfg.get("metrics") or {}
    unknown = sorted(set(metrics) - set(METRICS))
    if unknown:
        raise ValueError(f"{path}: unknown metric(s) {unknown}; known: {sorted(METRICS)}")
    gate = {m: float((v or {}).get("margin", 0.0)) for m, v in metrics.items()}
    alpha = float(cfg.get("alpha", 0.05))
    if not gate or not 0 < alpha < 1:
        raise ValueError(f"{path}: need at least one metric and 0 < alpha < 1")
    return gate, alpha
