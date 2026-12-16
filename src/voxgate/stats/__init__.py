"""Clustered, paired inference for comparing two runs (Lecture 03 §5)."""

from voxgate.stats.core import (
    cluster_bootstrap_ci,
    holm,
    mde,
    paired_deltas,
    sign_flip_pvalue,
    welch_pvalue,
)

__all__ = [
    "cluster_bootstrap_ci",
    "holm",
    "mde",
    "paired_deltas",
    "sign_flip_pvalue",
    "welch_pvalue",
]
