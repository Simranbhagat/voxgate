"""Agent spec → factory: rule | claude[:model] | ollama[:model] | ws://… | module:attr."""

from __future__ import annotations

import importlib
from collections.abc import Callable

from voxgate.agents.base import Agent
from voxgate.config import AgentConfig

AgentFactory = Callable[[AgentConfig], Agent]


class _Rule:
    def __call__(self, cfg: AgentConfig) -> Agent:
        from voxgate.agents.rule_based import RuleBasedAgent

        return RuleBasedAgent(cfg)


class _Claude:
    def __init__(self, model: str | None):
        self.model = model

    def __call__(self, cfg: AgentConfig) -> Agent:
        from voxgate.agents.claude import DEFAULT_MODEL, ClaudeAgent

        return ClaudeAgent(cfg, model=self.model or DEFAULT_MODEL)


class _Ollama:
    def __init__(self, model: str | None, system: str | None = None):
        self.model, self.system = model, system

    def __call__(self, cfg: AgentConfig) -> Agent:
        from voxgate.agents.ollama import DEFAULT_MODEL, OllamaAgent

        return OllamaAgent(cfg, model=self.model or DEFAULT_MODEL, system=self.system)


class _WebSocket:
    def __init__(self, url: str):
        self.url = url

    def __call__(self, cfg: AgentConfig) -> Agent:
        from voxgate.agents.websocket import WebSocketAgent

        return WebSocketAgent(self.url)


class _Import:
    def __init__(self, path: str):
        mod, _, attr = path.partition(":")
        self.target = getattr(importlib.import_module(mod), attr)

    def __call__(self, cfg: AgentConfig) -> Agent:
        try:
            return self.target(cfg)
        except TypeError:
            return self.target()


def resolve_agent(spec: str = "rule") -> AgentFactory:
    """Picklable factories, so runs can be spread over processes."""
    if spec in ("", "rule"):
        return _Rule()
    if spec == "claude" or spec.startswith("claude:"):
        return _Claude(spec.partition(":")[2] or None)
    if spec == "ollama" or spec.startswith("ollama:"):
        return _Ollama(spec.partition(":")[2] or None)
    if spec.startswith(("ws://", "wss://")):
        return _WebSocket(spec)
    if ":" in spec:
        return _Import(spec)
    raise ValueError(
        f"unknown agent {spec!r}: use rule, claude[:model], ws://host:port or mod:attr"
    )
