"""A deterministic slot-filling agent: the reference system for tests and fault injection.

It is generic: everything domain-specific (intents, slots, questions, tool calls) comes from the
scenario's `SlotDomain`. It runs behind the same `Agent` contract as any external agent, infers
the caller's intent from what it hears (it never sees the scenario), and its stochastic
behaviour (slips, giving up, think time) is seeded per run.
"""

from __future__ import annotations

import math
import random
from collections.abc import Generator
from typing import Any

from voxgate.agents.base import AgentTurn, CallContext, ToolError
from voxgate.config import AgentConfig

TRANSFER = "let me transfer you to a colleague"


class _Escalate(Exception):
    pass


Script = Generator[str, list[str], AgentTurn]


class RuleBasedAgent:
    def __init__(self, cfg: AgentConfig | None = None):
        self.cfg = cfg or AgentConfig()
        self.flags: list[str] = []

    # --- Agent protocol -----------------------------------------------------------------------

    def start(self, ctx: CallContext) -> AgentTurn:
        from voxgate.domain import load_domain
        from voxgate.domains.slots import SlotDomain

        self.ctx, self.rng = ctx, random.Random(ctx.seed)
        dom = load_domain(ctx.meta.get("domain") or "voxgate.domains.reservations")
        if not isinstance(dom, SlotDomain):
            raise TypeError("the rule-based agent needs a SlotDomain")
        self.dom = dom
        self._script = self._run()
        return self._say(next(self._script))

    def respond(self, heard: str) -> AgentTurn:
        if self.rng.random() < self.cfg.giveup_prob:
            self.flags.append("llm_giveup")
            return self._say(TRANSFER, end=True, outcome="escalated")
        try:
            return self._say(self._script.send(heard.split()))
        except StopIteration as stop:
            final: AgentTurn = stop.value
            final.think_ms = self._think()
            return final

    # --- internals ------------------------------------------------------------------------------

    def _think(self) -> float:
        c = self.cfg
        return c.llm_ms * math.exp(c.llm_sigma * self.rng.gauss(0, 1)) + c.llm_delay_ms

    def _say(self, text: str, **kw: Any) -> AgentTurn:
        return AgentTurn(text, think_ms=self._think(), **kw)

    def _slip(self) -> bool:
        return self.rng.random() < self.cfg.slip_prob

    def _tool(self, tool_name: str, /, **args: Any) -> Any:
        return self.ctx.tools.call(tool_name, **args)

    def _run(self) -> Script:
        try:
            return (yield from self._dialogue())
        except _Escalate:
            return AgentTurn(TRANSFER, end=True, outcome="escalated")

    def _identify(self) -> Script:
        dom = self.dom
        for _ in range(3):
            heard = yield "can i have your full name please"
            name = dom.name_type.parse(heard)
            if name and not self._slip():
                try:
                    return self._tool(dom.find_person_tool, name=name)
                except ToolError:
                    pass
            heard = yield "sorry could you spell your last name"
            try:
                return self._tool(dom.find_person_tool,
                                  last_name_spelled=dom.spelled.parse(heard) or "")  # fmt: skip
            except ToolError:
                continue
        raise _Escalate

    def _dialogue(self) -> Script:
        dom = self.dom
        heard = yield dom.greeting
        intent = None
        for _ in range(3):
            intent = next((i for i in dom.intents if any(w in heard for w in i.detect)), None)
            if intent:
                break
            heard = yield "sorry how can i help you today"
        if intent is None:
            raise _Escalate

        person = yield from self._identify()
        values: dict[str, Any] = {}

        def ask(slot: str) -> Script:
            sl = dom.slots[slot]
            q = intent.questions.get(slot, sl.question)
            for _ in range(4):
                v = sl.type.parse((yield q))
                if v is not None and not self._slip():
                    values[slot] = v
                    return AgentTurn("")
            raise _Escalate

        def apply(heard: list[str]) -> bool:
            """Take corrections from the caller's reply; True if anything was understood."""
            nonlocal person
            got = False
            for s in intent.slots:
                v = dom.slots[s].type.parse(heard)
                if v is not None:
                    values[s], got = v, True
            if "name" in heard:
                name = dom.name_type.parse(heard)
                try:
                    person = self._tool(dom.find_person_tool, name=name or "")
                    got = True
                except ToolError:
                    pass
            return got

        for s in intent.slots:
            yield from ask(s)

        def read_back() -> str:
            parts = [" ".join([dom.slots[s].readback, *dom.slots[s].type.say(values[s])]).strip()
                     for s in intent.slots]  # fmt: skip
            return f"{intent.readback_lead} {person['name'].lower()} {' '.join(parts)} " \
                   "is that right"  # fmt: skip

        for _attempt in range(4):
            if self.cfg.confirm:
                confirmed = False
                for _ in range(3):
                    heard = yield read_back()
                    if apply(heard):
                        continue
                    if any(w in heard for w in ("yes", "right", "that's")) and "no" not in heard:
                        confirmed = True
                        break
                if not confirmed:
                    raise _Escalate
            try:
                if self.cfg.cancel_before_rebook and intent.name == "change":
                    self.flags.append("cancel_before_rebook")
                intent.act(self._tool, person, values, unsafe=self.cfg.cancel_before_rebook)
                break
            except ToolError:
                heard = yield "sorry i can't find that is there another option"
                if not apply(heard):
                    for s in intent.slots:
                        yield from ask(s)
        else:
            raise _Escalate
        return AgentTurn("you're all set goodbye", end=True, outcome="completed")
