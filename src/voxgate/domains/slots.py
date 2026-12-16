"""A generic slot-filling domain engine.

Most task-oriented voice agents follow one shape: identify the caller, collect a few typed
values, read them back, then call a tool. `SlotDomain` captures that shape as configuration:

    intents   what the caller wants (book / change / cancel ...), which slots each needs, and
              the tool calls that carry it out
    slots     typed values to collect (date, time, party size ...), and how they're asked for
    tools     functions over the world tables, plus their JSON schemas for external agents

From that config voxgate derives everything the harness needs: a scripted caller that answers
from ground truth, a classifier that recognises which question the agent asked, entity labels
for scoring, and the reference rule-based agent (`voxgate.agents.rule_based`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from voxgate.domains.entities import EntityType, PersonName, Spelled, normalize
from voxgate.world import ToolRegistry, World

ToolCall = Callable[..., Any]  # tools(name, **args)


@dataclass
class Slot:
    name: str
    type: EntityType
    question: str  # how the reference agent asks for it
    ask_words: set[str]  # words that mark an agent utterance as asking for this slot
    prefix: list[str] = field(default_factory=list)  # caller says prefix + value, e.g. "at"
    readback: str = ""  # connector in a read-back, e.g. "on", "at", "for"


@dataclass
class Intent:
    name: str
    detect: list[str]  # caller words the reference agent uses to recognise the intent
    caller_line: str  # the caller's opening request
    slots: list[str]
    act: Callable[..., None]  # act(tools, person, values, unsafe=False); raises ToolError
    readback_lead: str = "so that is"
    questions: dict[str, str] = field(default_factory=dict)  # per-intent question overrides
    answers: dict[str, list[str]] = field(default_factory=dict)  # per-intent caller prefixes


END_RE = r"goodbye|all set|transfer|front desk|have a (good|great|nice)|bye\b"
CONFIRM_RE = (
    r"is (that|this|everything) (right|correct|ok)|shall i|should i|(can|could) you (please )?"
    r"confirm|does that (sound|look) (right|good|correct)|correct\b|right$"
)
NAME_RE = r"\byour (full |last |first )?name\b|\bname please\b|who (am i|i am) speaking"
GREETING_RE = r"how (can|may) i (help|assist)|what can i do for you|help you( today)?\b"
QUESTION_WORDS = {"what", "which", "when", "how", "could", "can", "would", "may", "do", "does",
                  "is", "are", "will", "shall", "should", "who", "where", "whose"}  # fmt: skip
UNAVAILABLE_RE = r"can't find|cannot find|not available|unavailable|isn't available|another"


class SlotDomain:
    def __init__(
        self,
        *,
        name: str,
        intents: list[Intent],
        slots: list[Slot],
        tools: dict[str, tuple[Callable[..., Any], bool]],
        tool_specs: list[dict[str, Any]],
        agent_brief: str,
        find_person_tool: str,
        person_table: str,
        person_key: str,
        record_table: str,
        record_key: str,
        greeting: str = "thanks for calling how can i help",
    ):
        self.name, self.intents, self.agent_brief = name, intents, agent_brief
        self.slots = {s.name: s for s in slots}
        self._tools, self.tool_specs = tools, tool_specs
        self.find_person_tool, self.greeting = find_person_tool, greeting
        self.person_table, self.person_key = person_table, person_key
        self.record_table, self.record_key = record_table, record_key
        self.name_type, self.spelled = PersonName(), Spelled()
        self.confusions: dict[str, list[str]] = {}
        for t in [self.name_type, self.spelled, *(s.type for s in slots)]:
            self.confusions.update(t.confusions)
        self.filler = ["the", "uh", "and", "a", "yeah", "on", "in", "um", "for"]

    # --- world -------------------------------------------------------------------------------

    def make_registry(self, world: World) -> ToolRegistry:
        reg = ToolRegistry(world)
        for name, (fn, side_effecting) in self._tools.items():
            reg.register(name, fn, side_effecting=side_effecting)
        return reg

    def intent(self, name: str) -> Intent:
        return next(i for i in self.intents if i.name == name)

    # --- what the caller understands of the agent --------------------------------------------

    def normalize(self, text: str) -> list[str]:
        return normalize(text)

    def classify(self, text: str) -> tuple[str, dict[str, Any]]:
        w = self.normalize(text)
        s = " ".join(w)
        if re.search(END_RE, s):
            return "end", {}
        if "spell" in w:
            return "spell", {}
        if re.search(CONFIRM_RE, s):
            rb: dict[str, Any] = {k: sl.type.parse(w) for k, sl in self.slots.items()}
            rb["tokens"] = w  # the caller picks out names: only it knows who it is
            return "confirm", rb
        if re.search(UNAVAILABLE_RE, s):
            return "unavailable", {}
        if "?" not in text and not (QUESTION_WORDS & set(w)):
            return "statement", {}  # the agent told the caller something; nothing to answer
        asked = [k for k, sl in self.slots.items() if sl.ask_words & set(w)]
        if re.search(NAME_RE, s):
            return "ask:name", {}
        if asked:
            return "ask:" + "+".join(asked), {}
        if re.search(GREETING_RE, s) or "help" in w:
            return "greeting", {}
        return "unknown", {}

    # --- the scripted caller ------------------------------------------------------------------

    def caller(self, scenario: Any) -> SlotCaller:
        return SlotCaller(self, scenario)

    def entity_slot(self, word: str, act: str) -> str:
        if act == "spell":
            return "letter"
        if act.startswith("ask:") and "+" not in act:
            return act[4:]
        for k, sl in self.slots.items():
            if word in sl.type.vocabulary():
                return k
        return "name"

    def to_speech(self, words: list[str], act: str) -> str:
        if act == "spell":
            return self.spelled.speech(words)
        return re.sub(r"\b([ap]) m\b", lambda m: m[1].upper() + "M", " ".join(words))

    def canonical_heard(self, heard: list[str], act: str) -> list[str]:
        if act == "spell":
            return [c for x in heard for c in (x if len(x) > 1 and x.isalpha() else [x])]
        return heard

    # --- attribution ----------------------------------------------------------------------------

    def person_of(self, initial_world: dict[str, list[dict]], args: dict[str, Any]) -> str:
        people = {p["id"]: p["name"] for p in initial_world.get(self.person_table, [])}
        owners = {r["id"]: r.get(self.person_key) for r in initial_world.get(self.record_table, [])}
        pid = args.get(self.person_key) or owners.get(args.get(self.record_key, ""))
        return people.get(pid, "")

    def action_tokens(self, actions: list[dict[str, Any]]) -> set[str]:
        """Spoken tokens of the values the agent acted on, from recorded tool arguments."""
        out: set[str] = set()
        for a in actions:
            for k, v in a["args"].items():
                sl = self.slots.get(k)
                if sl is not None:
                    try:
                        out.update(t for t in sl.type.say(v) if t in sl.type.vocabulary())
                    except (KeyError, ValueError, TypeError):
                        pass
            out.update(a.get("person", "").lower().split())
        return out


class SlotCaller:
    """Answers whatever the agent seems to ask, from the scenario's ground-truth facts."""

    def __init__(self, dom: SlotDomain, sc: Any):
        self.dom, self.sc = dom, sc
        self.f = sc.caller.facts
        self.intent = dom.intent(sc.caller.intent)
        # Names the caller would notice in a read-back: the customers' real names only. (ASR
        # confusion alternatives include ordinary words like "eight" and "read".)
        people = sc.initial_world.get(dom.person_table, [])
        self.name_vocab = {t for p in people for t in p["name"].lower().split()}

    def _answer(self, slot: str) -> tuple[list[str], dict[int, str]]:
        sl = self.dom.slots[slot]
        prefix = self.intent.answers.get(slot, sl.prefix)
        toks = sl.type.say(self.f[slot])
        vocab = sl.type.vocabulary()
        words = [*prefix, *toks]
        return words, {len(prefix) + i: slot for i, t in enumerate(toks) if t in vocab}

    def _join(self, parts: list[tuple[list[str], dict[int, str]]], lead: list[str]):
        words, ents = list(lead), {}
        for w, e in parts:
            ents.update({len(words) + i: s for i, s in e.items()})
            words += w
        return words, ents

    def say(self, act: str, readback: dict[str, Any] | None = None):
        f = self.f
        name = [f["first"], f["last"]]
        if act == "greeting":
            return self.intent.caller_line.split(), {}
        if act == "ask:name":
            return ["this", "is", *name], {2: "name", 3: "name"}
        if act == "spell":
            letters = list(f["last"])
            return letters, {i: "letter" for i in range(len(letters))}
        if act.startswith("ask:"):
            wanted = [s for s in act[4:].split("+") if s in f and s in self.intent.slots]
            if not wanted:
                return ["sorry", "i", "don't", "know"], {}
            return self._join([self._answer(s) for s in wanted], [])
        if act == "confirm":
            rb = readback or {}
            names = [t for t in rb.get("tokens", []) if t in self.name_vocab]
            if names and not (f["first"] in names and f["last"] in names):
                return ["no", "my", "name", "is", *name], {4: "name", 5: "name"}
            for s in self.intent.slots:
                if rb.get(s) is not None and rb[s] != f[s]:
                    return self._join([self._answer(s)], ["no"])
            return ["yes", "that's", "right"], {}
        if act == "unavailable":
            return self._join([self._answer(s) for s in self.intent.slots], ["no", "i", "said"])
        if act == "statement":
            return ["okay", "thank", "you"], {}
        if act == "unknown":
            # A confused caller restates what they want, with every detail, as real callers do.
            line = self.intent.caller_line.split()
            line = line[1:] if line and line[0] == "hi" else line
            return self._join([self._answer(s) for s in self.intent.slots], ["sorry", *line])
        raise ValueError(act)
