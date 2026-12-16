"""External agents: the WebSocket protocol, the Claude agent (with a fake client), resolution."""

import types

import pytest

from voxgate.agents.resolve import resolve_agent
from voxgate.agents.rule_based import RuleBasedAgent
from voxgate.config import AgentConfig, Condition
from voxgate.models import load_suite
from voxgate.sim import run_trial

pytest.importorskip("websockets")
from voxgate.agents.websocket import WebSocketAgent, serve  # noqa: E402

SUITE = load_suite("reservations")


@pytest.fixture(scope="module")
def ws_url():
    server, _ = serve(lambda: RuleBasedAgent(AgentConfig()), port=0)
    host, port = server.socket.getsockname()[:2]
    yield f"ws://{host}:{port}"
    server.shutdown()


def test_websocket_agent_is_indistinguishable_from_in_process(ws_url):
    """Conformance: the same agent over the wire gives byte-identical calls."""
    cfg = AgentConfig(giveup_prob=0, slip_prob=0)
    for sc in SUITE[:6] + SUITE[40:44] + SUITE[52:55]:
        local = run_trial(sc, cfg, Condition(), trial=0, suite_seed=0, run_seed=0,
                          agent_factory=lambda c: RuleBasedAgent(c))  # fmt: skip
        remote = run_trial(sc, cfg, Condition(), trial=0, suite_seed=0, run_seed=0,
                           agent_factory=lambda c: WebSocketAgent(ws_url))  # fmt: skip
        assert local.success == remote.success, sc.id
        assert local.tool_calls == remote.tool_calls, sc.id
        assert local.transcript == remote.transcript, sc.id


def _msg(content, stop="end_turn"):
    return types.SimpleNamespace(
        content=content,
        stop_reason=stop,
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def _text(t):
    return types.SimpleNamespace(type="text", text=t)


def _tool(i, name, args):
    return types.SimpleNamespace(type="tool_use", id=i, name=name, input=args)


class FakeClaude:
    """Scripted model responses: lets us test the agent loop without the API."""

    def __init__(self, script):
        self.script = list(script)
        self.messages = self

    def create(self, **kw):
        return self.script.pop(0)


def test_claude_agent_tool_loop_books_through_the_harness():
    from voxgate.agents.claude import ClaudeAgent

    sc = next(s for s in SUITE if s.id == "reservations.book.03")
    f = sc.caller.facts
    name = f"{f['first']} {f['last']}".title()
    cid = next(c["id"] for c in sc.initial_world["customers"] if c["name"] == name)
    booking = {"customer_id": cid, "date": f["date"], "time": f["time"],
               "party_size": f["party_size"]}  # fmt: skip
    script = [
        _msg([_text("Thanks for calling, how can I help?")]),
        _msg([_text("Sure. Could I get your full name?")]),
        _msg([_tool("t1", "find_customer", {"name": name})], "tool_use"),
        _msg([_text("Thanks. What date and time, and for how many people?")]),
        _msg([_tool("t2", "book_table", booking)], "tool_use"),
        _msg([_tool("t3", "end_call", {"outcome": "completed"})], "tool_use"),
        _msg([_text("You're booked. Goodbye!")]),
    ]
    fake = FakeClaude(script)
    tr = run_trial(sc, AgentConfig(), Condition(mode="text"), trial=0, suite_seed=0, run_seed=0,
                   agent_factory=lambda c: ClaudeAgent(c, client=fake))  # fmt: skip
    assert tr.tool_calls == ["find_customer", "book_table", "end_call"]
    assert tr.success and tr.clock == "wall"


def test_resolve_agent_specs():
    assert type(resolve_agent("rule")(AgentConfig())).__name__ == "RuleBasedAgent"
    assert type(resolve_agent("ws://localhost:1")(AgentConfig())).__name__ == "WebSocketAgent"
    assert type(resolve_agent("voxgate.agents.rule_based:RuleBasedAgent")(AgentConfig())).__name__ \
        == "RuleBasedAgent"  # fmt: skip
    with pytest.raises(ValueError):
        resolve_agent("nonsense")


def test_ollama_agent_tool_loop_with_scripted_model(monkeypatch):
    from voxgate.agents.ollama import OllamaAgent

    sc = next(s for s in SUITE if s.id == "reservations.book.03")
    f = sc.caller.facts
    name = f"{f['first']} {f['last']}".title()
    cid = next(c["id"] for c in sc.initial_world["customers"] if c["name"] == name)
    replies = iter([
        {"role": "assistant", "content": "Hello, how can I help?"},
        {"role": "assistant", "content": "May I have your full name?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "find_customer", "arguments": {"name": name}}}]},
        {"role": "assistant", "content": "What date and time, for how many people?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "book_table", "arguments": {
                "customer_id": cid, "date": f["date"], "time": f["time"],
                "party_size": f["party_size"]}}},
            {"function": {"name": "end_call", "arguments": {"outcome": "completed"}}}]},
    ])  # fmt: skip
    monkeypatch.setattr(OllamaAgent, "_chat", lambda self: next(replies))
    tr = run_trial(sc, AgentConfig(), Condition(mode="text"), trial=0, suite_seed=0, run_seed=0,
                   agent_factory=lambda c: OllamaAgent(c))  # fmt: skip
    assert tr.tool_calls == ["find_customer", "book_table", "end_call"]
    assert tr.success and tr.clock == "wall"
