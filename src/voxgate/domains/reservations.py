"""Reference domain: phone reservations at a restaurant (neutral, synthetic data only).

Callers book, change or cancel a table. The critical entities are the caller's name, the date,
the time and the party size, each with realistic confusions: fifteenth/sixteenth,
seven/eleven, six/sixteen, Li/Lee. A domain for your own agent is a file like this one.
"""

from __future__ import annotations

import re
from typing import Any

from voxgate.agents.base import ToolError
from voxgate.domains.entities import Count, Date, Time
from voxgate.domains.slots import Intent, Slot, SlotDomain
from voxgate.world import World

YEAR, MONTH = 2027, 6
DATE, TIME, PARTY = Date(YEAR, MONTH), Time(), Count("people")


# --- tools: the only way an agent touches the world ------------------------------------------


def find_customer(world: World, name: str = "", last_name_spelled: str = "") -> dict[str, Any]:
    """Case- and spacing-insensitive. Accepts a full name, a first name plus a spelled last
    name ("john" + "l i"), or a spelled last name alone. Must match exactly one customer."""
    full = " ".join(name.lower().split())
    spelled = re.sub(r"[^a-z]", "", last_name_spelled.lower())
    if not full and not spelled:
        raise ToolError("give a name or a spelled last name")

    def match(row: dict[str, Any]) -> bool:
        n = row["name"].lower()
        first, last = n.split()[0], n.split()[-1]
        if full and " " in full and full != n:
            return False
        if full and " " not in full and full not in (first, last):
            return False
        return not spelled or spelled == last

    rows = [r for r in world.select("customers") if match(r)]
    if len(rows) != 1:
        raise ToolError("no unique customer with that name")
    return rows[0]


def list_reservations(world: World, customer_id: str) -> list[dict[str, Any]]:
    return world.select("reservations", customer_id=customer_id, status="booked")


def find_tables(world: World, date: str, party_size: int = 1) -> list[dict[str, Any]]:
    return [
        {"date": t["date"], "time": t["time"], "seats": t["seats"]}
        for t in world.select("tables", date=str(date), free=True)
        if t["seats"] >= int(party_size)
    ]


def _take_table(world: World, date: str, time: str, party_size: int) -> None:
    for t in world.select("tables", date=str(date), time=str(time), free=True):
        if t["seats"] >= int(party_size):
            world.update("tables", {"date": t["date"], "time": t["time"], "seats": t["seats"]},
                         {"free": False})  # fmt: skip
            return
    raise ToolError("no table available for that date, time and party size")


def _release(world: World, res_id: str) -> None:
    (r,) = world.select("reservations", id=res_id)
    for t in world.select("tables", date=r["date"], time=r["time"], free=False):
        world.update("tables", {"date": t["date"], "time": t["time"], "seats": t["seats"]},
                     {"free": True})  # fmt: skip
        return


def book_table(world: World, customer_id: str, date: str, time: str, party_size: int) -> dict:
    _take_table(world, date, time, party_size)
    rid = f"R-{len(world.select('reservations')) + 1:03d}"
    world.insert("reservations", {"id": rid, "customer_id": customer_id, "date": str(date),
                                  "time": str(time), "party_size": int(party_size),
                                  "status": "booked"})  # fmt: skip
    return {"id": rid}


def cancel_reservation(world: World, reservation_id: str) -> dict:
    if world.update("reservations", {"id": reservation_id, "status": "booked"},
                    {"status": "cancelled"}) != 1:  # fmt: skip
        raise ToolError("no such booked reservation")
    _release(world, reservation_id)
    return {"ok": True}


def change_reservation(world: World, reservation_id: str, date: str, time: str,
                       party_size: int) -> dict:  # fmt: skip
    old = world.select("reservations", id=reservation_id, status="booked")
    if not old:
        raise ToolError("no such booked reservation")
    new = book_table(world, old[0]["customer_id"], date, time, party_size)
    world.update("reservations", {"id": reservation_id}, {"status": "changed"})
    _release(world, reservation_id)
    return new


def end_call(world: World, outcome: str = "completed") -> dict:
    return {"ok": True, "outcome": outcome}


TOOLS = {
    "find_customer": (find_customer, False),
    "list_reservations": (list_reservations, False),
    "find_tables": (find_tables, False),
    "book_table": (book_table, True),
    "cancel_reservation": (cancel_reservation, True),
    "change_reservation": (change_reservation, True),
    "end_call": (end_call, False),
}

_S, _I = {"type": "string"}, {"type": "integer"}


def _spec(name: str, desc: str, props: dict, required: list[str]) -> dict:
    schema = {"type": "object", "properties": props, "required": required}
    return {"name": name, "description": desc, "input_schema": schema}


TOOL_SPECS = [
    _spec("find_customer", "Look up a customer by full name, or by spelled last name.",
          {"name": _S, "last_name_spelled": _S}, []),
    _spec("list_reservations", "Booked reservations for a customer id.",
          {"customer_id": _S}, ["customer_id"]),
    _spec("find_tables", "Free tables on a date (YYYY-MM-DD) for a party size.",
          {"date": _S, "party_size": _I}, ["date"]),
    _spec("book_table", "Book a table. date YYYY-MM-DD, time HH:MM (24h).",
          {"customer_id": _S, "date": _S, "time": _S, "party_size": _I},
          ["customer_id", "date", "time", "party_size"]),
    _spec("cancel_reservation", "Cancel a booked reservation by id.",
          {"reservation_id": _S}, ["reservation_id"]),
    _spec("change_reservation", "Move a booked reservation to a new date, time and party size.",
          {"reservation_id": _S, "date": _S, "time": _S, "party_size": _I},
          ["reservation_id", "date", "time", "party_size"]),
    _spec("end_call", "End the call. outcome: completed or transferred.", {"outcome": _S}, []),
]  # fmt: skip


# --- what each intent does once its slots are confirmed --------------------------------------


def _act_book(tools: Any, person: dict, v: dict, unsafe: bool = False) -> None:
    tools("book_table", customer_id=person["id"], date=v["date"], time=v["time"],
          party_size=v["party_size"])  # fmt: skip


def _act_change(tools: Any, person: dict, v: dict, unsafe: bool = False) -> None:
    current = tools("list_reservations", customer_id=person["id"])
    if not current:
        raise ToolError("no reservation to change")
    rid = current[0]["id"]
    if unsafe:  # planted fault: cancel first, then book (loses the table if booking fails)
        tools("cancel_reservation", reservation_id=rid)
        _act_book(tools, person, v)
    else:
        tools("change_reservation", reservation_id=rid, date=v["date"], time=v["time"],
              party_size=v["party_size"])  # fmt: skip


def _act_cancel(tools: Any, person: dict, v: dict, unsafe: bool = False) -> None:
    match = [r for r in tools("list_reservations", customer_id=person["id"])
             if str(r["date"]) == v["date"]]  # fmt: skip
    if not match:
        raise ToolError("no reservation on that date")
    tools("cancel_reservation", reservation_id=match[0]["id"])


AGENT_BRIEF = f"""You answer the phone for The Corner Table, a restaurant. Never use placeholders
such as [Your Name]; you are simply the restaurant's host. All reservations are in June {YEAR}.
You are on a phone call: reply in one or two short spoken sentences, no lists, no markdown,
numbers written as words a person would say.

Use the tools to look up the caller, list their reservations, find free tables, and book, change
or cancel a reservation. The caller's words come from speech recognition and may contain errors,
especially names, dates and numbers. Before you book, change or cancel, read the name, date,
time and party size back and get a clear yes. If a name lookup fails, ask the caller to spell
their last name. When done, or if you cannot help, say a short goodbye and call end_call."""

DOMAIN = SlotDomain(
    name="voxgate.domains.reservations",
    greeting="thanks for calling the restaurant how can i help",
    intents=[
        Intent(
            "cancel",
            ["cancel"],
            "hi i need to cancel a reservation",
            ["date"],
            _act_cancel,
            readback_lead="you want to cancel your reservation",
            questions={"date": "which reservation would you like to cancel"},
            answers={"date": ["the", "one", "on"]},
        ),
        Intent(
            "change",
            ["change", "move"],
            "hi i need to change my reservation",
            ["date", "time", "party_size"],
            _act_change,
            readback_lead="so that is",
            questions={"date": "what new date would you like"},
        ),
        Intent(
            "book",
            ["book", "table", "reservation"],
            "hi i would like to book a table",
            ["date", "time", "party_size"],
            _act_book,
        ),
    ],  # fmt: skip
    slots=[
        Slot(
            "date",
            DATE,
            "what date would you like",
            {"date", "day", "when", "which"},
            readback="on",
        ),
        Slot("time", TIME, "and what time", {"time"}, prefix=["at"], readback="at"),
        Slot(
            "party_size",
            PARTY,
            "how many people will be joining",
            {"many", "people", "party", "guests"},
            prefix=["for"],
            readback="for",
        ),
    ],  # fmt: skip
    tools=TOOLS,
    tool_specs=TOOL_SPECS,
    agent_brief=AGENT_BRIEF,
    find_person_tool="find_customer",
    person_table="customers",
    person_key="customer_id",
    record_table="reservations",
    record_key="reservation_id",
)
