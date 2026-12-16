"""Acceptance tests for A1: Scenario validation and YAML loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from voxgate.models import Scenario, load_scenario

EXAMPLE = Path(__file__).parents[1] / "examples" / "reservations" / "book_simple.yaml"


def base(**overrides):
    data = {
        "id": "book_simple",
        "goal": "Book the 15th at 3pm",
        "initial_world": {"tables": [{"date": "2027-06-15", "free": True}], "reservations": []},
        "expected_state": {"reservations": [{"date": "2027-06-15"}]},
    }
    data.update(overrides)
    return data


def test_valid_scenario_constructs():
    s = Scenario(**base())
    assert s.max_turns == 20 and s.forbidden_state == {}


@pytest.mark.parametrize("field", ["expected_state", "forbidden_state"])
def test_unknown_table_in_success_spec_is_rejected(field):
    with pytest.raises(ValidationError, match="customers"):
        Scenario(**base(**{field: {"customers": [{"id": 1}]}}))


def test_vacuous_scenario_is_rejected():
    world = {"tables": [], "reservations": [{"date": "2027-06-15"}]}
    with pytest.raises(ValidationError, match="vacuous"):
        Scenario(**base(initial_world=world))


def test_max_turns_must_be_positive():
    with pytest.raises(ValidationError):
        Scenario(**base(max_turns=0))


def test_load_example_scenario():
    s = load_scenario(EXAMPLE)
    assert s.id == "reservations.book_simple"
    res = s.expected_state["reservations"][0]
    # Quote dates and times in YAML: unquoted 2027-06-15 parses to datetime.date and unquoted
    # 19:00 is the base-60 integer 1140 in YAML 1.1, and tools compare against strings.
    assert res["date"] == "2027-06-15"
    assert res["time"] == "19:00"


def test_missing_or_empty_suite_is_an_error(tmp_path):
    from voxgate.models import load_suite

    with pytest.raises(FileNotFoundError, match="not found"):
        load_suite(tmp_path / "nope")
    with pytest.raises(ValueError, match="no \\*.yaml"):
        load_suite(tmp_path)


def test_builtin_suite_by_name():
    from voxgate.models import load_suite

    assert len(load_suite("reservations")) == 60
