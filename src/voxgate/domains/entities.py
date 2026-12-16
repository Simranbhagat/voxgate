"""Typed entities: the critical values a voice agent must hear exactly.

Each type knows four things: how a caller says a value (spoken-form tokens), how to find a value
in a transcript, how to render tokens for a TTS engine, and which tokens an ASR plausibly
outputs instead (its confusion table). Some confusions are *other valid values* (a silent
wrong action, the dangerous case); others don't parse (the agent re-asks).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

NUMBER_WORDS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
    9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}  # fmt: skip
WORD_NUMBERS = {w: n for n, w in NUMBER_WORDS.items()}

ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
    8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
    14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 30: "thirtieth",
}  # fmt: skip
DAY_OF = {w: d for d, w in ORDINALS.items()}

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]  # fmt: skip

# What an ASR plausibly writes instead of each token.
NUMBER_CONFUSIONS = {
    "one": ["won", "nine"], "two": ["to", "ten"], "three": ["tree", "free"],
    "four": ["for", "fourteen"], "five": ["nine", "fine"], "six": ["sixteen", "sex"],
    "seven": ["eleven", "heaven"], "eight": ["eighteen", "ate"], "nine": ["five", "night"],
    "ten": ["two", "then"], "eleven": ["seven", "even"], "twelve": ["twenty", "delve"],
    "thirteen": ["thirty", "fourteen"], "fourteen": ["forty", "four"],
    "fifteen": ["fifty", "sixteen"], "sixteen": ["sixty", "six"],
    "seventeen": ["seventy", "seven"], "eighteen": ["eighty", "eight"],
    "nineteen": ["ninety", "nine"], "twenty": ["twelve", "plenty"],
}  # fmt: skip
ORDINAL_CONFUSIONS = {
    "first": ["third", "thirst"], "second": ["seven", "fecund"], "third": ["first", "bird"],
    "fourth": ["fourteenth", "for"], "fifth": ["sixth", "fit"], "sixth": ["fifth", "sick"],
    "seventh": ["seventeenth", "eleventh"], "eighth": ["eighteenth", "ate"],
    "ninth": ["nineteenth", "night"], "tenth": ["tense", "twentieth"],
    "eleventh": ["seventh", "level"], "twelfth": ["twelve", "shelf"],
    "thirteenth": ["thirtieth", "thirty"], "fourteenth": ["fortieth", "fourth"],
    "fifteenth": ["sixteenth", "fiftieth"], "sixteenth": ["fifteenth", "sixtieth"],
    "seventeenth": ["seventh", "seventieth"], "eighteenth": ["eighth", "eightieth"],
    "nineteenth": ["ninth", "ninetieth"], "twentieth": ["twenty", "tenth"],
    "thirtieth": ["thirteenth", "thirty"],
}  # fmt: skip
MERIDIEM_CONFUSIONS = {"a": ["eight", "p"], "p": ["b", "a"]}
LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_CONFUSIONS = {c: [x for x in "bcdeptvgmn" if x != c][:3] for c in LETTERS}

# Common first and last names, and the homophones an ASR can't spell correctly.
NAME_CONFUSIONS = {
    "maria": ["mario", "marie"], "mario": ["maria"], "john": ["jon", "joan"],
    "anna": ["hannah", "ana"], "li": ["lee", "lie"], "lee": ["li"], "chen": ["chan", "shen"],
    "kim": ["tim"], "dan": ["ben"], "ali": ["ollie"], "nina": ["lena"], "omar": ["oscar"],
    "sara": ["sarah", "zara"], "alan": ["allen", "helen"], "kate": ["cate", "eight"],
    "lopez": ["lopes"], "patel": ["battle"], "khan": ["con", "kahn"], "rao": ["row"],
    "singh": ["sing"], "ruiz": ["reese"], "reid": ["read", "reed"], "gray": ["grey"],
    "smith": ["smyth"], "brown": ["browne"], "clark": ["clarke"], "shaw": ["shore"],
}  # fmt: skip


@dataclass
class EntityType:
    """Base class. Subclasses implement say / parse; confusions are a token table."""

    name: str
    confusions: dict[str, list[str]] = field(default_factory=dict)

    def say(self, value: Any) -> list[str]:
        raise NotImplementedError

    def parse(self, tokens: list[str]) -> Any:
        """The last value of this type in `tokens`, or None."""
        raise NotImplementedError

    def speech(self, tokens: list[str]) -> str:
        return " ".join(tokens)

    def vocabulary(self) -> set[str]:
        return set(self.confusions)


class PersonName(EntityType):
    def __init__(self) -> None:
        super().__init__("name", NAME_CONFUSIONS)

    def say(self, value: str) -> list[str]:
        return value.lower().split()

    def parse(self, tokens: list[str]) -> str | None:
        return " ".join(tokens[-2:]).title() if len(tokens) >= 2 else None


class Date(EntityType):
    """A day in a fixed month: 'june the fifteenth'. Values are ISO date strings."""

    def __init__(self, year: int, month: int) -> None:
        super().__init__("date", ORDINAL_CONFUSIONS)
        self.year, self.month = year, month

    def value(self, day: int) -> str:
        return dt.date(self.year, self.month, day).isoformat()

    def say(self, value: str) -> list[str]:
        return [MONTHS[self.month - 1], "the", ORDINALS[dt.date.fromisoformat(value).day]]

    def parse(self, tokens: list[str]) -> str | None:
        days = [DAY_OF[w] for w in tokens if w in DAY_OF]
        return self.value(days[-1]) if days else None

    def token(self, value: str) -> str:
        return ORDINALS.get(dt.date.fromisoformat(str(value)).day, "")


class Time(EntityType):
    """An hour: 'seven p m'. Values are 'HH:00' strings (24 h)."""

    def __init__(self) -> None:
        super().__init__("time", {**{k: v for k, v in NUMBER_CONFUSIONS.items()
                                     if WORD_NUMBERS[k] <= 12}, **MERIDIEM_CONFUSIONS})  # fmt: skip

    def say(self, value: str) -> list[str]:
        h = int(str(value)[:2])
        return [NUMBER_WORDS[h % 12 or 12], "a" if h < 12 else "p", "m"]

    def parse(self, tokens: list[str]) -> str | None:
        for i in range(len(tokens) - 3, -1, -1):
            w = tokens[i]
            if (w in WORD_NUMBERS and WORD_NUMBERS[w] <= 12 and tokens[i + 1] in ("a", "p")
                    and tokens[i + 2] == "m"):  # fmt: skip
                h = WORD_NUMBERS[w] % 12 + (12 if tokens[i + 1] == "p" else 0)
                return f"{h:02d}:00"
        return None

    def speech(self, tokens: list[str]) -> str:
        return re.sub(r"\b([ap]) m\b", lambda m: m[1].upper() + "M", " ".join(tokens))


class Count(EntityType):
    """A small number with a unit: 'six people'."""

    def __init__(self, unit: str = "people") -> None:
        super().__init__("count", NUMBER_CONFUSIONS)
        self.unit = unit

    def say(self, value: int) -> list[str]:
        return [NUMBER_WORDS[int(value)], self.unit]

    def parse(self, tokens: list[str]) -> int | None:
        for i in range(len(tokens) - 1, -1, -1):
            w = tokens[i]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            prev = tokens[i - 1] if i else ""
            if w in WORD_NUMBERS and (nxt in (self.unit, "of", "guests") or prev == "of"):
                return WORD_NUMBERS[w]
        return None


class Spelled(EntityType):
    def __init__(self) -> None:
        super().__init__("letter", LETTER_CONFUSIONS)

    def say(self, value: str) -> list[str]:
        return list(value.lower())

    def parse(self, tokens: list[str]) -> str | None:
        return "".join(tokens).title() if tokens else None

    def speech(self, tokens: list[str]) -> str:
        return " ".join(f"{t.upper()}." for t in tokens)


def normalize(text: str, month: int | None = None) -> list[str]:
    """Spoken-form tokens: '7:00 PM on June 15th, party of 6' -> seven p m on june fifteenth ..."""
    s = text.lower().replace("p.m.", "pm").replace("a.m.", "am")
    s = re.sub(r"\b(\d{1,2}):00\b", r"\1", s)
    s = re.sub(r"\b(\d{1,2})\s*(am|pm)\b",
               lambda m: f"{NUMBER_WORDS.get(int(m[1]), m[1])} {m[2][0]} m", s)  # fmt: skip
    s = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", lambda m: ORDINALS.get(int(m[1]), m[0]), s)
    month_re = "|".join(MONTHS)
    s = re.sub(rf"\b({month_re}) (\d{{1,2}})\b",
               lambda m: f"{m[1]} {ORDINALS.get(int(m[2]), m[2])}", s)  # fmt: skip
    s = re.sub(r"\b(am|pm)\b", lambda m: f"{m[1][0]} m", s)
    s = re.sub(r"\b(\d{1,2})\b", lambda m: NUMBER_WORDS.get(int(m[1]), m[1]), s)
    return re.findall(r"[a-z']+", s)
