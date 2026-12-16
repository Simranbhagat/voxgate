"""A reference LLM agent: Claude answers the phone, using the harness's tools.

This is the "real agent" the fault-injection study can't be: its behaviour is not scripted, so
running voxgate against it tests the instrument on the kind of system it is built for.
Needs `pip install voxgate[judge]` and credentials (`ant auth login` or ANTHROPIC_API_KEY).
Think time is wall clock (no `think_ms`), so latency metrics include real model latency.
"""

from __future__ import annotations

import json
from typing import Any

from voxgate.agents.base import AgentTurn, CallContext
from voxgate.config import AgentConfig

# Voice agents trade depth for speed: a small model at low effort.
DEFAULT_MODEL = "claude-haiku-5-5"


def _brief(ctx: CallContext) -> str:
    from voxgate.domain import DEFAULT_DOMAIN, load_domain

    return ctx.meta.get("brief") or load_domain(DEFAULT_DOMAIN).agent_brief


class ClaudeAgent:
    def __init__(
        self,
        cfg: AgentConfig | None = None,
        *,
        model: str = DEFAULT_MODEL,
        client: Any = None,
        max_tool_rounds: int = 6,
    ):
        self.model, self.max_tool_rounds = model, max_tool_rounds
        self._client = client
        self.flags: list[str] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def start(self, ctx: CallContext) -> AgentTurn:
        self.ctx = ctx
        self.system = _brief(ctx)
        self.tools = [s for s in ctx.tools.specs]
        self.messages: list[dict[str, Any]] = [
            {"role": "user", "content": "[The call has connected. Greet the caller.]"}
        ]
        return self._turn()

    def respond(self, heard: str) -> AgentTurn:
        self.messages.append({"role": "user", "content": heard or "[silence]"})
        return self._turn()

    def _turn(self) -> AgentTurn:
        ended, outcome = False, None
        for _ in range(self.max_tool_rounds):
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                output_config={"effort": "low"},
                system=self.system,
                tools=self.tools,
                messages=self.messages,
            )
            self.usage["input_tokens"] += resp.usage.input_tokens
            self.usage["output_tokens"] += resp.usage.output_tokens
            self.messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason != "tool_use" or not calls:
                text = " ".join(b.text for b in resp.content if b.type == "text").strip()
                return AgentTurn(text or "sorry, one moment", end=ended, outcome=outcome)
            results = []
            for b in calls:
                if b.name == "end_call":
                    ended = True
                    outcome = "escalated" if b.input.get("outcome") == "transferred" else (
                        "completed")  # fmt: skip
                try:
                    out = self.ctx.tools.call(b.name, **b.input)
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": json.dumps(out, default=str)})  # fmt: skip
                except Exception as exc:
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": str(exc), "is_error": True})  # fmt: skip
            self.messages.append({"role": "user", "content": results})
        self.flags.append("tool_round_limit")
        return AgentTurn("let me transfer you to the front desk", end=True, outcome="escalated")
