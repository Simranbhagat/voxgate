"""A reference LLM agent running locally on Ollama: free, offline, real model behaviour.

    ollama serve & ollama pull qwen2.5:7b
    voxgate run --agent ollama:qwen2.5:7b

Uses Ollama's native /api/chat with tool calling (no extra dependency). Sampling is seeded with
the call's agent seed, so a run is reproducible and two run seeds differ like two CI runs.
Think time is wall clock, so latency metrics reflect the model on this machine.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from voxgate.agents.base import AgentTurn, CallContext
from voxgate.config import AgentConfig

DEFAULT_MODEL = "qwen2.5:7b"


def _host() -> str:
    h = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    return h if h.startswith("http") else f"http://{h}"


class OllamaAgent:
    def __init__(
        self,
        cfg: AgentConfig | None = None,
        *,
        model: str = DEFAULT_MODEL,
        system: str | None = None,
        temperature: float = 0.7,
        max_tool_rounds: int = 6,
        timeout_s: float = 120.0,
    ):
        self.model, self.system_override = model, system
        self.temperature, self.max_tool_rounds, self.timeout_s = (
            temperature,
            max_tool_rounds,
            timeout_s,
        )
        self.flags: list[str] = []
        self.usage = {"prompt_tokens": 0, "output_tokens": 0}

    def start(self, ctx: CallContext) -> AgentTurn:
        from voxgate.domain import DEFAULT_DOMAIN, load_domain

        self.ctx = ctx
        system = self.system_override or ctx.meta.get("brief") or \
            load_domain(DEFAULT_DOMAIN).agent_brief  # fmt: skip
        self.tools = [{"type": "function", "function": {"name": s["name"],
                       "description": s["description"], "parameters": s["input_schema"]}}
                      for s in ctx.tools.specs]  # fmt: skip
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": "[The call has connected. Greet the caller.]"},
        ]
        return self._turn()

    def respond(self, heard: str) -> AgentTurn:
        self.messages.append({"role": "user", "content": heard or "[silence]"})
        return self._turn()

    def _chat(self) -> dict[str, Any]:
        body = json.dumps({
            "model": self.model, "messages": self.messages, "tools": self.tools,
            "stream": False,
            "options": {"temperature": self.temperature, "seed": self.ctx.seed % (2**31)},
        }).encode()  # fmt: skip
        req = urllib.request.Request(f"{_host()}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read())
        self.usage["prompt_tokens"] += out.get("prompt_eval_count", 0)
        self.usage["output_tokens"] += out.get("eval_count", 0)
        return out["message"]

    def _turn(self) -> AgentTurn:
        ended, outcome = False, None
        for _ in range(self.max_tool_rounds):
            msg = self._chat()
            self.messages.append({k: v for k, v in msg.items() if k in
                                  ("role", "content", "tool_calls")})  # fmt: skip
            calls = msg.get("tool_calls") or []
            if not calls:
                text = (msg.get("content") or "").strip()
                return AgentTurn(text or "sorry, one moment", end=ended, outcome=outcome)
            for c in calls:
                fn = c.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if name == "end_call":
                    ended = True
                    outcome = "escalated" if args.get("outcome") == "transferred" else "completed"
                try:
                    result = json.dumps(self.ctx.tools.call(name, **args), default=str)
                except Exception as exc:  # refusals go back to the model
                    result = json.dumps({"error": str(exc)})
                self.messages.append({"role": "tool", "content": result, "tool_name": name})
            if ended:
                # many small models stop after end_call without a goodbye: speak one for them
                return AgentTurn("thank you for calling goodbye", end=True, outcome=outcome)
        self.flags.append("tool_round_limit")
        return AgentTurn("let me transfer you to a colleague", end=True, outcome="escalated")
