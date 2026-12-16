"""Expose an agent over the voxgate.v1 WebSocket protocol, then point voxgate at it.

    python examples/ws_agent/serve.py            # terminal 1: serves the reference agent
    voxgate run --agent ws://127.0.0.1:8765      # terminal 2

Replace `MyAgent` with a thin wrapper around your own agent: `start` returns the greeting,
`respond(heard)` returns what to say next, and tool calls go through `ctx.tools.call(...)` so
the harness can execute and record them. In production you would implement the protocol in
your agent's own stack (see docs/guide.md) instead of importing voxgate.
"""

import time

from voxgate.agents import AgentTurn, CallContext
from voxgate.agents.rule_based import RuleBasedAgent
from voxgate.agents.websocket import serve


class MyAgent:
    """Wraps the reference agent but drops its simulated think time, so the harness measures
    real wall-clock latency, as it would for your agent."""

    def __init__(self) -> None:
        self.inner = RuleBasedAgent()

    def start(self, ctx: CallContext) -> AgentTurn:
        turn = self.inner.start(ctx)
        turn.think_ms = None
        return turn

    def respond(self, heard: str) -> AgentTurn:
        turn = self.inner.respond(heard)
        turn.think_ms = None
        return turn


if __name__ == "__main__":
    server, _ = serve(MyAgent, host="127.0.0.1", port=8765)
    print("voxgate.v1 agent on ws://127.0.0.1:8765 (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
