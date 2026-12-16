"""Simulator invariants that make the paired statistics valid."""

import numpy as np
import pytest

from voxgate.gate import compare
from voxgate.models import load_suite
from voxgate.runner import run_suite
from voxgate.sim import AgentConfig, Condition, _rng, hear, run_trial

SUITE = load_suite("reservations")


@pytest.fixture(scope="module")
def base():
    return run_suite(SUITE, AgentConfig(), Condition(), trials=3, run_seed=1)


def test_suite_shape():
    assert len(SUITE) == 60
    assert sum("barge_in" in s.tags for s in SUITE) >= 15


def test_same_seeds_are_byte_identical():
    a = run_trial(SUITE[0], AgentConfig(), Condition(), trial=0, suite_seed=0, run_seed=1)
    b = run_trial(SUITE[0], AgentConfig(), Condition(), trial=0, suite_seed=0, run_seed=1)
    assert a == b  # NFR-2


def test_asr_errors_are_monotone_coupled():
    """Same draws, higher rate: the baseline's errors are a subset of the candidate's."""
    words = "march the fifteenth at three p m".split()
    ents = {2, 4, 5}
    for k in range(200):
        lo = hear(words, ents, AgentConfig(asr_entity_err=0.05), Condition(), _rng("t", k))
        hi = hear(words, ents, AgentConfig(asr_entity_err=0.15), Condition(), _rng("t", k))
        if len(lo) == len(hi) == len(words):
            err_lo = {i for i in ents if lo[i] != words[i]}
            err_hi = {i for i in ents if hi[i] != words[i]}
            assert err_lo <= err_hi


def test_text_mode_has_no_channel_effects():
    r = run_suite(SUITE, AgentConfig(), Condition(mode="text"), trials=1)
    assert np.nanmean(r.values["entity_error_rate"]) == 0
    assert np.nanmean(r.values["cut_in_rate"]) == 0


def test_null_comparison_passes(base):
    other = run_suite(SUITE, AgentConfig(), Condition(), trials=3, run_seed=2)
    assert compare(base, other).verdict == "pass"


@pytest.mark.parametrize(
    ("change", "metric"),
    [
        ({"llm_delay_ms": 400}, "v2v_p95_ms"),
        ({"endpoint_ms": 120}, "cut_in_rate"),
        ({"barge_in": False}, "barge_in_miss"),
        ({"cancel_before_rebook": True}, "safety_violation"),
    ],
)
def test_planted_fault_is_blocked_on_the_right_metric(base, change, metric):
    cand = run_suite(SUITE, AgentConfig(**change), Condition(), trials=3, run_seed=2)
    dec = compare(base, cand)
    assert dec.verdict == "block" and metric in dec.blocked_by


def test_compare_refuses_different_suites(base):
    other = run_suite(SUITE[:10], AgentConfig(), Condition(), trials=3)
    with pytest.raises(ValueError):
        compare(base, other)
