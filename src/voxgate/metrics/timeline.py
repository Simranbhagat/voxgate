"""Turn-taking metrics as plain arithmetic on one trial's event timeline (Lecture 03 §3)."""

from __future__ import annotations

from collections import defaultdict

from voxgate.sim import Event

BARGE_MISS_MS = 500.0
DEAD_AIR_MS = 2000.0


def _by_turn(events: list[Event]) -> dict[int, dict[str, float]]:
    turns: dict[int, dict[str, float]] = defaultdict(dict)
    for e in events:
        turns[e.turn][e.kind] = e.t
    return turns


def voice_to_voice_ms(events: list[Event]) -> list[float]:
    """Per caller turn that wasn't cut in on: agent response start − scripted end of speech."""
    out = []
    for t in _by_turn(events).values():
        if "user_speech_end" in t and t["agent_response_ready"] >= t["user_speech_end"]:
            out.append(t["agent_response_ready"] - t["user_speech_end"])
    return out


def cut_in_flags(events: list[Event]) -> list[bool]:
    """Per caller turn: did the agent start talking before the caller's scripted end?"""
    return [
        t["agent_response_ready"] < t["user_speech_end"]
        for t in _by_turn(events).values()
        if "user_speech_end" in t
    ]


def barge_in_stop_ms(events: list[Event]) -> list[float]:
    """Per scripted interruption: agent audio end − barge-in time."""
    return [
        t["agent_audio_end"] - t["barge_in"] for t in _by_turn(events).values() if "barge_in" in t
    ]
