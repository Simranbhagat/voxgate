"""A domain is everything voxgate needs to know about one kind of call (FR-S3).

The harness, metrics and statistics are domain-free. A domain module supplies the world's tools,
how a scripted caller answers each kind of question, how the caller recognises which question
the agent asked, and which spoken words are critical entities and how an ASR confuses them.

Point a scenario at your own domain with `domain: mypackage.mydomain` in its YAML; the module
must expose `DOMAIN`, an object with the attributes below. `voxgate.domains.reservations` is
the reference, built on the generic slot-filling engine in `voxgate.domains.slots`; most domains
need only a config like it.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any, Protocol

from voxgate.world import ToolRegistry, World

DEFAULT_DOMAIN = "voxgate.domains.reservations"


class CallerLike(Protocol):
    def say(self, act: str, readback: dict[str, Any] | None = None) -> tuple[list[str], set[int]]:
        """Words for this act, and the indices of the critical-entity words."""
        ...


class Domain(Protocol):
    name: str
    tool_specs: list[dict[str, Any]]  # JSON-schema tool definitions shown to external agents
    confusions: dict[str, list[str]]  # entity word -> what an ASR plausibly outputs instead
    filler: list[str]  # words a simulated ASR inserts
    agent_brief: str  # system prompt for the reference LLM agent

    def make_registry(self, world: World) -> ToolRegistry: ...
    def classify(self, text: str) -> tuple[str, dict[str, Any]]: ...
    def normalize(self, text: str) -> list[str]: ...
    def caller(self, scenario: Any) -> CallerLike: ...
    def entity_slot(self, word: str, act: str) -> str: ...
    def action_tokens(self, actions: list[dict[str, Any]]) -> set[str]: ...
    def person_of(self, initial_world: dict[str, Any], args: dict[str, Any]) -> str: ...

    # optional, used by audio mode (defaults: join with spaces / leave as is)
    # def to_speech(self, words: list[str], act: str) -> str: ...
    # def canonical_heard(self, heard: list[str], act: str) -> list[str]: ...


REQUIRED = (
    "name", "tool_specs", "confusions", "filler", "agent_brief", "make_registry", "classify",
    "normalize", "caller", "entity_slot", "action_tokens", "person_of",
)  # fmt: skip


@lru_cache(maxsize=32)
def load_domain(path: str) -> Domain:
    mod = importlib.import_module(path)
    dom = getattr(mod, "DOMAIN", None)
    if dom is None:
        raise ValueError(f"domain module {path!r} has no DOMAIN object")
    missing = [a for a in REQUIRED if not hasattr(dom, a)]
    if missing:
        raise ValueError(f"domain {path!r} is missing {missing}")
    return dom
