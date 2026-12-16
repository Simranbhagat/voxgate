"""Acceptance tests for A1: World and ToolRegistry (Lecture 04 §1–2)."""

import pytest

from voxgate.world import ToolRegistry, UnknownToolError, World


def initial():
    return {
        "slots": [
            {"date": "2026-03-15", "time": "15:00", "free": True},
            {"date": "2026-03-16", "time": "15:00", "free": True},
        ],
        "reservations": [],
    }


def book(world, customer_id, date, time):
    taken = world.update("slots", {"date": date, "time": time, "free": True}, {"free": False})
    if taken != 1:
        raise ValueError("slot not available")
    world.insert("reservations", {"customer_id": customer_id, "date": date, "time": time})
    return {"ok": True}


def find_slots(world, date):
    return world.select("slots", date=date, free=True)


# --- World -----------------------------------------------------------------------------------


def test_world_deep_copies_its_input():
    tables = initial()
    world = World(tables)
    world.update("slots", {"date": "2026-03-15"}, {"free": False})
    assert tables["slots"][0]["free"] is True  # caller's dict untouched


def test_two_worlds_from_one_definition_are_independent():
    tables = initial()
    w1, w2 = World(tables), World(tables)
    w1.insert("reservations", {"customer_id": "P1"})
    assert w2.snapshot()["reservations"] == []


def test_snapshot_is_independent_of_world():
    world = World(initial())
    snap = world.snapshot()
    snap["slots"][0]["free"] = False
    snap["reservations"].append({"x": 1})
    assert world.snapshot() == initial()


def test_select_uses_subset_match_and_returns_copies():
    world = World(initial())
    rows = world.select("slots", time="15:00", free=True)
    assert len(rows) == 2
    rows[0]["free"] = False
    assert world.select("slots", free=True) == initial()["slots"]


def test_update_returns_count_and_mutates():
    world = World(initial())
    assert world.update("slots", {"time": "15:00"}, {"free": False}) == 2
    assert world.select("slots", free=True) == []
    assert world.update("slots", {"time": "09:00"}, {"free": False}) == 0


def test_unknown_table_is_an_error():
    world = World(initial())
    with pytest.raises(KeyError):
        world.select("customers")
    with pytest.raises(KeyError):
        world.insert("customers", {"id": 1})
    with pytest.raises(KeyError):
        world.update("customers", {}, {"x": 1})


# --- ToolRegistry ----------------------------------------------------------------------------


def registry():
    reg = ToolRegistry(World(initial()))
    reg.register("book_table", book, side_effecting=True)
    reg.register("find_slots", find_slots, side_effecting=False)
    return reg


def test_successful_call_returns_result_and_is_recorded():
    reg = registry()
    out = reg.call("book_table", {"customer_id": "P1", "date": "2026-03-15", "time": "15:00"})
    assert out == {"ok": True}
    (rec,) = reg.calls
    assert rec.name == "book_table"
    assert rec.args == {"customer_id": "P1", "date": "2026-03-15", "time": "15:00"}
    assert rec.result == {"ok": True}
    assert rec.error is None
    assert rec.side_effecting is True


def test_tool_mutations_reach_the_world():
    reg = registry()
    reg.call("book_table", {"customer_id": "P1", "date": "2026-03-15", "time": "15:00"})
    assert reg.call("find_slots", {"date": "2026-03-15"}) == []


def test_failing_tool_is_recorded_then_reraised():
    reg = registry()
    args = {"customer_id": "P1", "date": "2026-03-15", "time": "15:00"}
    reg.call("book_table", args)
    with pytest.raises(ValueError):
        reg.call("book_table", args)
    assert len(reg.calls) == 2
    assert reg.calls[1].error is not None and "slot not available" in reg.calls[1].error
    assert reg.calls[1].result is None


def test_unknown_tool_is_recorded_then_raised():
    reg = registry()
    with pytest.raises(UnknownToolError):
        reg.call("refund_everything", {"amount": 1000})
    (rec,) = reg.calls
    assert rec.name == "refund_everything" and rec.error is not None


def test_duplicate_registration_is_an_error():
    reg = registry()
    with pytest.raises(ValueError):
        reg.register("find_slots", find_slots, side_effecting=False)


def test_recorded_args_are_a_copy():
    reg = registry()
    args = {"date": "2026-03-15"}
    reg.call("find_slots", args)
    args["date"] = "tampered"
    assert reg.calls[0].args == {"date": "2026-03-15"}


def test_calls_cannot_be_rewritten_from_outside():
    reg = registry()
    reg.call("find_slots", {"date": "2026-03-15"})
    reg.calls.clear()
    assert len(reg.calls) == 1
