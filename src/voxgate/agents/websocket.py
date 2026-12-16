"""voxgate wire protocol v1: drive an agent running in another process or on another machine.

Text frames, one JSON object each. The harness is the client; the agent is the server.

    harness → agent   {"type": "start", "protocol": "voxgate.v1", "call_id": "...", "tools": [...]}
    harness → agent   {"type": "user", "text": "what the ASR heard"}
    agent  → harness  {"type": "tool_call", "id": "1", "name": "book_table", "args": {...}}
    harness → agent   {"type": "tool_result", "id": "1", "result": ...}   or   "error": "..."
    agent  → harness  {"type": "say", "text": "...", "end": false, "outcome": null,
                       "think_ms": null}

After "start" and after every "user", the agent sends any number of tool calls (one at a time,
waiting for each result) and then exactly one "say". Tools always run in the harness, against
the scenario's world, so every call is recorded. "think_ms" is optional: omit it and the harness
measures wall-clock time, which is what you want for a real agent.

`serve()` exposes any in-process `Agent` over this protocol: useful as a reference
implementation and for testing an adapter. Requires `pip install voxgate[ws]`.
"""

from __future__ import annotations

import itertools
import json
import threading
from collections.abc import Callable
from typing import Any

from voxgate.agents.base import Agent, AgentTurn, CallContext, ToolError

PROTOCOL = "voxgate.v1"


class ProtocolError(RuntimeError):
    pass


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


class WebSocketAgent:
    """Harness-side adapter: makes a remote agent look like a local `Agent`."""

    def __init__(self, url: str, *, timeout_s: float = 30.0, max_tool_calls: int = 20):
        self.url, self.timeout_s, self.max_tool_calls = url, timeout_s, max_tool_calls
        self.flags: list[str] = []
        self._ws: Any = None

    def start(self, ctx: CallContext) -> AgentTurn:
        from websockets.sync.client import connect

        self.ctx = ctx
        self._conn = connect(self.url, open_timeout=self.timeout_s)
        self._ws = self._conn.__enter__()
        self._send({"type": "start", "protocol": PROTOCOL, "call_id": ctx.call_id,
                    "tools": ctx.tools.specs})  # fmt: skip
        return self._until_say()

    def respond(self, heard: str) -> AgentTurn:
        self._send({"type": "user", "text": heard})
        return self._until_say()

    def close(self) -> None:
        if self._ws is not None:
            self._conn.__exit__(None, None, None)
            self._ws = None

    def _send(self, msg: dict[str, Any]) -> None:
        self._ws.send(_dumps(msg))

    def _until_say(self) -> AgentTurn:
        for _ in range(self.max_tool_calls + 1):
            try:
                msg = json.loads(self._ws.recv(timeout=self.timeout_s))
            except TimeoutError as exc:
                raise ProtocolError(f"agent sent nothing for {self.timeout_s}s") from exc
            kind = msg.get("type")
            if kind == "say":
                return AgentTurn(
                    str(msg.get("text", "")),
                    end=bool(msg.get("end", False)),
                    outcome=msg.get("outcome"),
                    think_ms=msg.get("think_ms"),
                )
            if kind == "tool_call":
                reply: dict[str, Any] = {"type": "tool_result", "id": msg.get("id")}
                try:
                    reply["result"] = self.ctx.tools.call(msg["name"], **(msg.get("args") or {}))
                except KeyError:
                    reply["error"] = f"unknown tool {msg.get('name')!r}"
                except Exception as exc:  # tool refusals go back to the agent, not up the stack
                    reply["error"] = str(exc)
                self._send(reply)
                continue
            raise ProtocolError(f"unexpected message from agent: {msg!r}")
        raise ProtocolError(f"more than {self.max_tool_calls} tool calls in one turn")


class _RemoteTools:
    """Agent-side stand-in for ToolBox: each call is a round trip to the harness."""

    def __init__(self, ws: Any, specs: list[dict[str, Any]]):
        self._ws, self.specs = ws, specs
        self._ids = itertools.count(1)
        self.cost_ms = 0.0

    def call(self, tool_name: str, /, **args: Any) -> Any:
        call_id = str(next(self._ids))
        self._ws.send(_dumps({"type": "tool_call", "id": call_id, "name": tool_name,
                              "args": args}))  # fmt: skip
        msg = json.loads(self._ws.recv())
        if msg.get("type") != "tool_result" or msg.get("id") != call_id:
            raise ProtocolError(f"expected tool_result {call_id}, got {msg!r}")
        if "error" in msg:
            raise ToolError(msg["error"])
        return msg.get("result")


def _say(ws: Any, turn: AgentTurn) -> None:
    ws.send(_dumps({"type": "say", "text": turn.say, "end": turn.end, "outcome": turn.outcome,
                    "think_ms": turn.think_ms}))  # fmt: skip


def serve(
    agent_factory: Callable[[], Agent], host: str = "127.0.0.1", port: int = 8765
) -> tuple[Any, threading.Thread]:
    """Serve `agent_factory()` (one agent per connection) in a background thread.

    Returns (server, thread); call server.shutdown() to stop. Port 0 picks a free port
    (read it from server.socket.getsockname()).
    """
    from websockets.sync.server import serve as ws_serve

    def handler(ws: Any) -> None:
        start = json.loads(ws.recv())
        if start.get("type") != "start" or start.get("protocol") != PROTOCOL:
            ws.close(1002, "expected voxgate.v1 start")
            return
        agent = agent_factory()
        tools = _RemoteTools(ws, start.get("tools", []))
        seed = int.from_bytes(str(start.get("call_id", "")).encode()[:4].ljust(4, b"\0"), "big")
        _say(ws, agent.start(CallContext(tools=tools, seed=seed,  # type: ignore[arg-type]
                                         call_id=start.get("call_id", ""))))  # fmt: skip
        for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "user":
                _say(ws, agent.respond(msg.get("text", "")))

    server = ws_serve(handler, host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
