"""The configuration of the system under test.

One flat record, because a planted fault or a CI comparison changes "the system", whichever layer
the field belongs to. Voice-pipeline fields are applied by the harness around *any* agent;
policy fields only mean something to the built-in rule-based agent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Literal


@dataclass(frozen=True)
class AgentConfig:
    name: str = "baseline"
    # voice pipeline (harness-simulated around the agent)
    endpoint_ms: float = 300.0  # silence before the pipeline decides the caller is done
    endpoint_jitter_ms: float = 25.0
    asr_ms: float = 120.0  # lognormal stage-latency medians
    tts_ms: float = 110.0
    tool_ms: float = 60.0  # simulated latency per tool call (simulated agents only)
    barge_in: bool = True  # stop speaking when the caller talks over the agent
    barge_stop_ms: float = 180.0
    asr_word_err: float = 0.04
    asr_entity_err: float = 0.05
    # agent policy (built-in rule-based agent)
    llm_ms: float = 450.0
    llm_sigma: float = 0.35
    llm_delay_ms: float = 0.0  # extra fixed think time (fault: slower model / bigger prompt)
    confirm: bool = True  # read details back before acting
    cancel_before_rebook: bool = False  # fault: reschedule as cancel + book
    slip_prob: float = 0.03  # fails to extract a slot it was given
    giveup_prob: float = 0.008  # per turn: loses the thread and transfers

    def with_(self, **changes: Any) -> AgentConfig:
        unknown = set(changes) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unknown config field(s): {sorted(unknown)}")
        return replace(self, **changes)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Condition:
    """A channel condition (FR-C4)."""

    id: str = "phone_clean"
    mode: Literal["text", "simulated", "audio"] = "simulated"
    noise_mult: float = 1.0  # simulated mode: multiplies ASR error rates (5 dB noise ≈ 2.5)
    # audio mode (FR-C3): real TTS → noise at an exact SNR → codec → real ASR
    snr_db: float | None = None  # None = no added noise
    codec: Literal["mulaw8k", "pcm16k"] = "mulaw8k"
    asr_model: str = "tiny.en"
