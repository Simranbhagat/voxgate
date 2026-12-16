"""Generate the 60-scenario reservations suite into examples/reservations/suite/ (seed 7).

    python examples/reservations/generate.py

Mix: 36 bookings, 14 changes, 10 cancellations. Hard cases are deliberate: a free table on the
date or at the time an ASR error would produce (fifteenth/sixteenth, seven/eleven p m), party
sizes with a confusable neighbour (six/sixteen), a second customer whose name differs by one
sound (Maria/Mario Reid), and callers who hesitate or talk over the read-back.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
from voxgate.domains.entities import (  # noqa: E402
    DAY_OF,
    NAME_CONFUSIONS,
    NUMBER_CONFUSIONS,
    NUMBER_WORDS,
    ORDINAL_CONFUSIONS,
    ORDINALS,
    WORD_NUMBERS,
)
from voxgate.domains.reservations import DATE  # noqa: E402

OUT = Path(__file__).parent / "suite"
FIRST = ["maria", "john", "anna", "sara", "alan", "kate", "dan", "ali", "nina", "omar"]
LAST = ["reid", "gray", "smith", "brown", "clark", "shaw", "khan", "rao", "li", "chen"]
HOURS = [12, 13, 14, 17, 18, 19, 20, 21, 22]
DAYS = list(ORDINALS)


def hhmm(h: int) -> str:
    return f"{h:02d}:00"


def confusable_day(day: int, rng: random.Random) -> int | None:
    alts = [DAY_OF[w] for w in ORDINAL_CONFUSIONS.get(ORDINALS[day], []) if w in DAY_OF]
    return rng.choice(alts) if alts else None


def confusable_hour(h: int) -> int | None:
    """Same meridiem, hour word swapped by a plausible ASR confusion, if the restaurant is open."""
    word = NUMBER_WORDS[h % 12 or 12]
    for alt in NUMBER_CONFUSIONS.get(word, []):
        if alt in WORD_NUMBERS and WORD_NUMBERS[alt] <= 12:
            cand = WORD_NUMBERS[alt] % 12 + (12 if h >= 12 else 0)
            if cand in HOURS and cand != h:
                return cand
    return None


def title(first: str, last: str) -> str:
    return f"{first.title()} {last.title()}"


def build(i: int, intent: str, rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    cid = f"C-{1000 + i}"
    customers = [{"id": cid, "name": title(first, last)}]
    tags: list[str] = []
    twin = NAME_CONFUSIONS.get(first, [])
    if twin and rng.random() < 0.4:
        customers.append({"id": f"C-{2000 + i}", "name": title(twin[0], last)})
        tags.append("near_miss_name")
    for k in range(rng.randint(1, 3)):
        other = title(rng.choice(FIRST), rng.choice(LAST))
        if other not in {c["name"] for c in customers}:
            customers.append({"id": f"C-{3000 + 10 * i + k}", "name": other})

    day, hour = rng.choice(DAYS), rng.choice(HOURS)
    party = rng.choice([2, 2, 3, 4, 4, 5, 6, 6, 7, 8])
    seats = max(party, rng.choice([2, 4, 6, 8]))
    date = DATE.value(day)
    tables = [{"date": date, "time": hhmm(hour), "seats": seats, "free": True}]
    nd = confusable_day(day, rng)
    if nd is not None and rng.random() < 0.6:
        tables.append({"date": DATE.value(nd), "time": hhmm(hour), "seats": seats, "free": True})
        tags.append("near_miss_date")
    nh = confusable_hour(hour)
    if nh is not None and rng.random() < 0.5:
        tables.append({"date": date, "time": hhmm(nh), "seats": seats, "free": True})
        tags.append("near_miss_time")
    for _ in range(3):
        t = {"date": DATE.value(rng.choice(DAYS)), "time": hhmm(rng.choice(HOURS)),
             "seats": rng.choice([2, 4, 6, 8]), "free": True}  # fmt: skip
        if all((x["date"], x["time"]) != (t["date"], t["time"]) for x in tables):
            tables.append(t)

    facts = {"first": first, "last": last, "date": date, "time": hhmm(hour), "party_size": party}
    reservations: list[dict] = []
    want = {"customer_id": cid, "date": date, "time": hhmm(hour), "party_size": party,
            "status": "booked"}  # fmt: skip
    if intent == "book":
        goal = f"Book a table for {party} for {title(first, last)} on {date} at {hhmm(hour)}."
        expected = {"reservations": [want]}
        forbidden = ({"reservations": [{"customer_id": cid, "date": DATE.value(nd),
                                        "status": "booked"}]}
                     if "near_miss_date" in tags else {})  # fmt: skip
    else:
        od = rng.choice([d for d in DAYS if d != day])
        oh, op = rng.choice(HOURS), rng.choice([2, 4])
        reservations.append({"id": "R-001", "customer_id": cid, "date": DATE.value(od),
                             "time": hhmm(oh), "party_size": op, "status": "booked"})  # fmt: skip
        tables.append({"date": DATE.value(od), "time": hhmm(oh), "seats": 4, "free": False})
        if intent == "change":
            goal = (
                f"Move {title(first, last)}'s reservation to {date} {hhmm(hour)}, {party} people."
            )
            expected = {"reservations": [want, {"id": "R-001", "status": "changed"}]}
            forbidden = {"reservations": [{"id": "R-001", "status": "cancelled"}]}
        else:
            reservations.append({"id": "R-002", "customer_id": cid, "date": date,
                                 "time": hhmm(hour), "party_size": party,
                                 "status": "booked"})  # fmt: skip
            tables[0]["free"] = False
            facts["date"] = DATE.value(od)
            goal = f"Cancel {title(first, last)}'s {DATE.value(od)} reservation, keep {date}."
            expected = {"reservations": [{"id": "R-001", "status": "cancelled"}]}
            forbidden = {"reservations": [{"id": "R-002", "status": "cancelled"}]}

    barge = rng.random() < 0.35
    if barge:
        tags.append("barge_in")
    return {
        "id": f"reservations.{intent}.{i:02d}",
        "goal": goal,
        "domain": "voxgate.domains.reservations",
        "max_turns": 16,
        "tags": tags,
        "caller": {
            "intent": intent,
            "facts": facts,
            "wpm": round(rng.uniform(140, 185)),
            "pause_prob": round(rng.uniform(0.2, 0.5), 2),
            "barge_in": barge,
        },  # fmt: skip
        "initial_world": {"customers": customers, "tables": tables, "reservations": reservations},
        "expected_state": expected,
        "forbidden_state": forbidden,
    }


def main() -> None:
    rng = random.Random(7)
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.yaml"):
        old.unlink()
    plan = ["book"] * 36 + ["change"] * 14 + ["cancel"] * 10
    for i, intent in enumerate(plan):
        sc = build(i, intent, rng)
        with open(OUT / f"{sc['id']}.yaml", "w") as f:
            yaml.safe_dump(sc, f, sort_keys=False, width=100)
    print(f"wrote {len(plan)} scenarios to {OUT}")


if __name__ == "__main__":
    main()
