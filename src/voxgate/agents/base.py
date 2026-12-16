"""The contract between the harness and an agent under test.

The harness owns the caller, the voice channel, the clock and the world. The agent owns only
what to say and which tools to call. It sees the caller exactly as its ASR would (text, possibly
wrong), and it touches the world only through `ToolBox`, which records every call (FR-A4).

A turn-based text protocol is enough for the voice layer to be simulated around the agent:
the harness turns the agent's words into timed speech, applies endpointing and barge-in, and
measures the agent's think time (wall clock for real agents, or a declared `think_ms` for
simulated ones).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from voxgate.world import ToolRegistry


class ToolError(Exception):
    """A tool refused or failed. Agents should catch it and recover (re-ask, apologise)."""


@dataclass
class AgentTurn:
    say: str
    end: bool = False  # the agent hung up or transferred after saying this
    outcome: str | None = None  # the agent's own claim (completed/escalated); never scored
    think_ms: float | None = None  # simulated agents declare it; None = harness measures wall


class ToolBox:
    """The only door from an agent to the world. Times and records every call."""

    def __init__(self, registry: ToolRegistry, specs: list[dict[str, Any]], cost_ms: float = 0.0):
        self._reg = registry
        self.specs = specs
        self.cost_ms = cost_ms  # simulated tool latency per call
        self.elapsed_ms = 0.0  # simulated time spent in tools since the harness last read it
        self.wall_ms = 0.0

    def call(self, tool_name: str, /, **args: Any) -> Any:
        self.elapsed_ms += self.cost_ms
        t0 = time.perf_counter()
        try:
            return self._reg.call(tool_name, args)
        finally:
            self.wall_ms += (time.perf_counter() - t0) * 1000

    @property
    def names(self) -> list[str]:
        return [c.name for c in self._reg.calls]

    def take_elapsed(self) -> float:
        t, self.elapsed_ms = self.elapsed_ms, 0.0
        return t


@dataclass
class CallContext:
    tools: ToolBox
    seed: int  # for the agent's own randomness; differs per run, like a real agent's sampling
    call_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Agent(Protocol):
    def start(self, ctx: CallContext) -> AgentTurn:
        """Called when the call connects. Returns the agent's opening line."""
        ...

    def respond(self, heard: str) -> AgentTurn:
        """Called with what the agent's ASR heard the caller say."""
        ...
