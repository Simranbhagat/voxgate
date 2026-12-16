"""Scenario definitions (FR-S1). See docs/ERD.md for the full entity model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from voxgate.metrics.task import is_vacuous

Tables = dict[str, list[dict[str, Any]]]


class CallerSpec(BaseModel):
    """What the simulated caller knows and how they speak. The simulator owns this ground truth."""

    intent: str = "book"  # one of the domain's intents
    facts: dict[str, Any] = Field(default_factory=dict)  # first, last, and one value per slot
    wpm: float = Field(default=160.0, gt=0)  # speaking rate
    pause_prob: float = Field(default=0.35, ge=0, le=1)  # chance of a mid-utterance hesitation
    barge_in: bool = False  # interrupts the agent's read-back with "yes, that's right"
    voice: str | None = None  # audio mode TTS voice; default picks one of five accents by id


class Scenario(BaseModel):
    id: str
    goal: str
    initial_world: Tables
    expected_state: Tables
    forbidden_state: Tables = Field(default_factory=dict)
    max_turns: int = Field(default=20, gt=0)
    caller: CallerSpec = Field(default_factory=CallerSpec)
    domain: str = "voxgate.domains.reservations"  # module exposing DOMAIN (voxgate.domain)
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_success_spec(self) -> Scenario:
        for field in ("expected_state", "forbidden_state"):
            unknown = sorted(set(getattr(self, field)) - set(self.initial_world))
            if unknown:
                raise ValueError(f"{field} names tables not in initial_world: {unknown}")
        if is_vacuous(self.initial_world, self.expected_state):
            raise ValueError("scenario is vacuous: doing nothing already meets expected_state")
        return self


def load_scenario(path: str | Path) -> Scenario:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping, got {type(data).__name__}")
    try:
        return Scenario(**data)
    except Exception as exc:  # name the file: the pydantic message alone doesn't
        raise ValueError(f"{path}: {exc}") from exc


def suite_hash(scenarios: list[Scenario]) -> str:
    """Content hash of a suite (FR-S2). Paired comparisons are only valid on the same hash."""
    import hashlib
    import json

    blob = json.dumps(
        [s.model_dump(mode="json") for s in sorted(scenarios, key=lambda s: s.id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


BUILTIN_SUITES = {"reservations": "reservations"}


def resolve_suite(spec: str | Path) -> Path:
    """A suite directory, or the name of a built-in suite ("reservations")."""
    p = Path(spec)
    if p.is_dir():
        return p
    name = str(spec)
    if name in BUILTIN_SUITES:
        packaged = Path(__file__).parent / "suites" / BUILTIN_SUITES[name]  # installed wheel
        repo = Path(__file__).parents[2] / "examples" / name / "suite"  # source checkout
        for cand in (packaged, repo):
            if cand.is_dir():
                return cand
    raise FileNotFoundError(
        f"suite {str(spec)!r} not found: pass a directory of scenario YAML files, "
        f"or a built-in suite name ({', '.join(BUILTIN_SUITES)})"
    )


def load_suite(directory: str | Path) -> list[Scenario]:
    """Every *.yaml in a suite directory (or built-in suite), sorted by scenario id."""
    path = resolve_suite(directory)
    scenarios = [load_scenario(p) for p in sorted(path.glob("*.yaml"))]
    if not scenarios:
        raise ValueError(f"suite {path} contains no *.yaml scenarios")
    ids = [s.id for s in scenarios]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"suite {path}: duplicate scenario ids {dupes}")
    return sorted(scenarios, key=lambda s: s.id)
