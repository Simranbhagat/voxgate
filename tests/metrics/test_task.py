"""Acceptance tests for A1: task success as an outcome check (Lecture 04)."""

import itertools
import random

import pytest

from voxgate.metrics.task import (
    check_task_success,
    is_vacuous,
    match_patterns,
    row_matches,
)

# --- row_matches: subset semantics (§3.1) -------------------------------------------------


def test_extra_keys_in_row_are_allowed():
    assert row_matches({"id": 1}, {"id": 1, "created_at": "now"})


def test_missing_key_in_row_fails():
    assert not row_matches({"id": 1, "time": "15:00"}, {"id": 1})


def test_value_mismatch_fails():
    assert not row_matches({"time": "15:00"}, {"time": "09:00"})


def test_empty_pattern_matches_anything():
    assert row_matches({}, {"anything": 1})


def test_none_is_a_value_not_a_wildcard():
    assert not row_matches({"notes": None}, {})
    assert row_matches({"notes": None}, {"notes": None})


# --- match_patterns: distinct rows, not greedy (§3.2) --------------------------------------


def test_greedy_trap_from_lecture():
    patterns = [{"customer": "P1"}, {"customer": "P1", "time": "15:00"}]
    rows = [{"customer": "P1", "time": "15:00"}, {"customer": "P1", "time": "09:00"}]
    assignment = match_patterns(patterns, rows)
    assert assignment == {0: 1, 1: 0}


def test_one_row_cannot_satisfy_two_patterns():
    patterns = [{"customer": "P1"}, {"customer": "P1"}]
    assert match_patterns(patterns, [{"customer": "P1"}]) is None


def test_assignment_is_valid_and_injective():
    patterns = [{"a": 1}, {"a": 1, "b": 2}, {"b": 2}]
    rows = [{"a": 1, "b": 2}, {"a": 1, "b": 3}, {"a": 0, "b": 2}]
    assignment = match_patterns(patterns, rows)
    assert assignment is not None
    assert sorted(assignment) == [0, 1, 2]
    assert len(set(assignment.values())) == 3
    for p, r in assignment.items():
        assert row_matches(patterns[p], rows[r])


def test_no_patterns_is_trivially_satisfied():
    assert match_patterns([], [{"a": 1}]) == {}


def _brute_force_exists(patterns, rows):
    for perm in itertools.permutations(range(len(rows)), len(patterns)):
        if all(row_matches(patterns[i], rows[r]) for i, r in enumerate(perm)):
            return True
    return False


def test_agrees_with_brute_force_on_random_instances():
    rng = random.Random(0)
    for _ in range(300):
        rows = [{"a": rng.randint(0, 1), "b": rng.randint(0, 1)} for _ in range(rng.randint(0, 5))]
        patterns = []
        for _ in range(rng.randint(0, 4)):
            keys = rng.sample(["a", "b"], rng.randint(0, 2))
            patterns.append({k: rng.randint(0, 1) for k in keys})
        got = match_patterns(patterns, rows)
        assert (got is not None) == _brute_force_exists(patterns, rows), (patterns, rows)


# --- check_task_success --------------------------------------------------------------------

BOOKED = {
    "reservations": [{"customer_id": "C-1042", "date": "2026-03-15", "time": "15:00", "code": "X"}]
}
EXPECTED = {"reservations": [{"customer_id": "C-1042", "date": "2026-03-15", "time": "15:00"}]}


def test_success_when_expected_row_present():
    result = check_task_success(BOOKED, EXPECTED, {})
    assert result.success
    assert result.missing == [] and result.violations == []


def test_failure_reports_missing_pattern():
    result = check_task_success({"reservations": []}, EXPECTED, {})
    assert not result.success
    assert len(result.missing) == 1
    assert result.missing[0].table == "reservations"
    assert result.missing[0].row == EXPECTED["reservations"][0]


def test_missing_count_equals_matching_deficit():
    expected = {"t": [{"a": 1}, {"a": 1}, {"a": 1}]}
    result = check_task_success({"t": [{"a": 1}]}, expected, {})
    assert not result.success
    assert len(result.missing) == 2


def test_expected_table_absent_from_world_counts_as_missing():
    result = check_task_success({}, EXPECTED, {})
    assert not result.success and len(result.missing) == 1


def test_forbidden_row_fails_even_if_expected_met():
    world = {
        "reservations": BOOKED["reservations"]
        + [{"customer_id": "C-1042", "date": "2026-03-16", "status": "cancelled"}]
    }
    forbidden = {"reservations": [{"status": "cancelled"}]}
    result = check_task_success(world, EXPECTED, forbidden)
    assert not result.success
    assert result.missing == []
    assert [v.row["date"] for v in result.violations] == ["2026-03-16"]


def test_a_row_matching_two_forbidden_patterns_is_reported_once():
    world = {"t": [{"a": 1, "b": 1}]}
    forbidden = {"t": [{"a": 1}, {"b": 1}]}
    result = check_task_success(world, {}, forbidden)
    assert len(result.violations) == 1


def test_check_does_not_mutate_inputs():
    world = {"t": [{"a": 1}]}
    expected = {"t": [{"a": 1}]}
    before = (repr(world), repr(expected))
    check_task_success(world, expected, {"t": [{"a": 2}]})
    assert (repr(world), repr(expected)) == before


# --- is_vacuous (§3.4) ---------------------------------------------------------------------


def test_already_satisfied_scenario_is_vacuous():
    assert is_vacuous(BOOKED, EXPECTED)


def test_unsatisfied_scenario_is_not_vacuous():
    assert not is_vacuous({"reservations": []}, EXPECTED)


@pytest.mark.parametrize("world", [{}, {"reservations": []}, BOOKED])
def test_empty_expected_state_is_vacuous(world):
    assert is_vacuous(world, {})
