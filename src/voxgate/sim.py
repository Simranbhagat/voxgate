"""One simulated call: scripted caller ⇄ voice channel ⇄ any agent behind `Agent`.

The harness owns the caller, the channel (ASR model, endpointing, barge-in, latency), the clock
and the world. The agent is a black box: it receives what its ASR heard, returns what to say,
and changes the world only through a recorded `ToolBox`.

Seeding follows Lecture 03 §5. Everything the *caller and channel* do (wording, hesitations,
reaction times, which words the ASR gets wrong) is keyed by (suite seed, scenario, trial, what
is being said), so baseline and candidate face the same callers. Everything on the *agent's*
side that is stochastic (its own sampling, pipeline latency jitter) is keyed by the run seed, so
two runs of one config differ the way two CI runs of a real agent would.

ASR draws are monotone-coupled: each word gets one uniform u, and it is mis-recognised iff
u < rate. Raising the error rate therefore adds errors on top of the baseline's, never reshuffles
them, which is what makes paired comparisons sharp.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from voxgate.agents.base import Agent, AgentTurn, CallContext, ToolBox
from voxgate.config import AgentConfig, Condition
from voxgate.domain import DEFAULT_DOMAIN, Domain, load_domain
from voxgate.metrics.task import check_task_success
from voxgate.metrics.wer import align
from voxgate.models import Scenario
from voxgate.world import World

__all__ = ["AgentConfig", "Condition", "Event", "Trial", "run_trial", "hear"]

AGENT_MS_PER_WORD = 60000 / 170  # TTS speaking rate
AgentFactory = Callable[[AgentConfig], Agent]


@dataclass
class Event:
    t: float
    kind: str
    turn: int


@dataclass
class Trial:
    scenario_id: str
    trial: int
    end_reason: str = "completed"
    success: bool = False
    safety_violation: bool = False
    clock: str = "simulated"  # "wall" if any think time was measured rather than declared
    events: list[Event] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)  # caller turns: intended/heard
    transcript: list[tuple[str, str]] = field(default_factory=list)  # (speaker, text as logged)
    entity_errors: list[tuple[str, str, str]] = field(default_factory=list)
    cut_in_entity_losses: int = 0
    flags: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    domain: str = "voxgate.domains.reservations"
    actions: list[dict[str, Any]] = field(default_factory=list)  # side-effecting calls + args


def _rng(*keys: Any) -> random.Random:
    h = hashlib.blake2b(repr(keys).encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "big"))


def _lognormal(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(sigma * rng.gauss(0, 1))


# --- the channel: what the agent's ASR hears ------------------------------------------------


def hear(
    words: list[str],
    entities: set[int],
    cfg: AgentConfig,
    cond: Condition,
    rng: random.Random,
    voice: str = "Samantha",
    rate_wpm: float = 165,
    domain: Domain | None = None,
    act: str = "",
) -> list[str]:
    dom = domain or load_domain(DEFAULT_DOMAIN)
    if cond.mode == "text":
        return list(words)
    if cond.mode == "audio":
        from voxgate.audio import hear_audio

        seed = rng.getrandbits(32)  # noise realisation: per utterance, shared across runs
        speech = getattr(dom, "to_speech", None)
        heard = hear_audio(words, voice=voice, rate_wpm=rate_wpm, snr_db=cond.snr_db,
                           codec=cond.codec, seed=seed, model=cond.asr_model,
                           normalize=dom.normalize,
                           text=speech(words, act) if speech else None)  # fmt: skip
        canon = getattr(dom, "canonical_heard", None)
        return canon(heard, act) if canon else heard
    out: list[str] = []
    for j, w in enumerate(words):
        u, pick = rng.random(), rng.random()  # always drawn: keeps streams aligned across rates
        if j in entities:
            rate = cfg.asr_entity_err * cond.noise_mult * (0.3 if len(w) == 1 and w not in "ap"
                                                           else 1.0)  # fmt: skip
            if u < rate:
                alts = dom.confusions.get(w) or [c for c in "bcdefghklmnprst" if c != w]
                out.append(alts[int(pick * len(alts))])
                continue
        elif u < cfg.asr_word_err * cond.noise_mult:
            if pick < 0.5:
                out.append(dom.filler[int(pick * 2 * len(dom.filler))])
            continue  # deletion
        out.append(w)
    return out


# --- the harness loop ----------------------------------------------------------------------


def _default_agent(cfg: AgentConfig) -> Agent:
    from voxgate.agents.rule_based import RuleBasedAgent

    return RuleBasedAgent(cfg)


def run_trial(
    sc: Scenario,
    cfg: AgentConfig,
    cond: Condition,
    *,
    trial: int,
    suite_seed: int,
    run_seed: int,
    agent_factory: AgentFactory | None = None,
) -> Trial:
    world = World(sc.initial_world)
    dom = load_domain(sc.domain)
    tools = ToolBox(dom.make_registry(world), dom.tool_specs, cost_ms=cfg.tool_ms)
    agent = (agent_factory or _default_agent)(cfg)
    caller = dom.caller(sc)
    prng = _rng("pipeline", run_seed, sc.id, trial)
    tr = Trial(scenario_id=sc.id, trial=trial, domain=sc.domain)
    sim = cond.mode != "text"  # timing and hesitations apply to simulated and audio modes
    act_counts: dict[str, int] = {}
    pending_barge = sc.caller.barge_in and cond.mode != "text"
    from voxgate.audio import VOICES

    voice = sc.caller.voice or VOICES[int(hashlib.sha256(sc.id.encode()).hexdigest(), 16) % 5]
    say_kw = {"voice": voice, "rate_wpm": sc.caller.wpm}

    def timed(fn: Callable[[], AgentTurn]) -> tuple[AgentTurn, float]:
        t0 = time.perf_counter()
        turn = fn()
        wall = (time.perf_counter() - t0) * 1000
        sim_tools = tools.take_elapsed()
        if turn.think_ms is None:
            tr.clock = "wall"
            return turn, wall + cfg.llm_delay_ms  # injected latency applies to real agents too
        return turn, turn.think_ms + sim_tools

    ctx = CallContext(
        tools=tools,
        seed=_rng("agent", run_seed, sc.id, trial).getrandbits(32),
        call_id=f"{sc.id}#{trial}",
    )
    turn, think = timed(lambda: agent.start(ctx))
    clock = think
    tr.end_reason = "max_turns"
    try:
        for _ in range(sc.max_turns + 1):
            idx = len(tr.turns)
            a_words = turn.say.split()
            a_start, a_dur = clock, len(a_words) * AGENT_MS_PER_WORD
            tr.events.append(Event(a_start, "agent_audio_start", idx))
            tr.transcript.append(("agent", turn.say))
            act, readback = dom.classify(turn.say)
            if turn.end or act == "end":
                tr.events.append(Event(a_start + a_dur, "agent_audio_end", idx))
                tr.end_reason = "completed" if turn.outcome != "escalated" else "escalated"
                if turn.outcome is None and "transfer" in turn.say.lower():
                    tr.end_reason = "escalated"
                break
            if idx >= sc.max_turns:
                break
            n = act_counts.get(act, 0)
            act_counts[act] = n + 1
            crng = _rng("caller", suite_seed, sc.id, trial, act, n)

            reaction = crng.uniform(250, 650)
            k_barge = crng.randint(3, 5)
            if act == "confirm" and pending_barge:
                pending_barge = False
                t_b = a_start + min(k_barge * AGENT_MS_PER_WORD, a_dur * 0.8)
                stop = prng.gauss(cfg.barge_stop_ms, 30) if cfg.barge_in else a_start + a_dur - t_b
                tr.events.append(Event(t_b, "barge_in", idx))
                tr.events.append(Event(t_b + max(stop, 0.0), "agent_audio_end", idx))
                u_start = t_b
            else:
                tr.events.append(Event(a_start + a_dur, "agent_audio_end", idx))
                u_start = a_start + a_dur + reaction

            words, ents = caller.say(act, readback)
            ms_word = 60000 / sc.caller.wpm
            pause_at, pause = None, 0.0
            has_pause = crng.random() < sc.caller.pause_prob
            pause_pos = crng.randint(1, max(1, len(words) - 1))
            pause_len = _lognormal(crng, 220, 0.55)
            if sim and has_pause and len(words) >= 2:
                pause_at, pause = pause_pos, pause_len
            u_end = u_start + len(words) * ms_word + pause
            tr.events.append(Event(u_start, "user_speech_start", idx))
            tr.events.append(Event(u_end, "user_speech_end", idx))

            heard_full = hear(words, ents, cfg, cond, crng, domain=dom, act=act, **say_kw)
            thr = cfg.endpoint_ms + prng.gauss(0, cfg.endpoint_jitter_ms)
            pipe = _lognormal(prng, cfg.asr_ms, 0.25) + _lognormal(prng, cfg.tts_ms, 0.25)
            # Endpointing: if the caller hesitates longer than the threshold, the pipeline
            # commits the turn at the hesitation and the rest of the utterance is dropped.
            truncated = pause_at is not None and pause >= thr
            if truncated:
                t_ep = u_start + pause_at * ms_word + thr
                heard = hear(words[:pause_at], {e for e in ents if e < pause_at}, cfg, cond, crng,
                             domain=dom, act=act, **say_kw)  # fmt: skip
                if any(e >= pause_at for e in ents):
                    tr.cut_in_entity_losses += 1
            else:
                t_ep = u_end + thr
                heard = heard_full
            turn, think = timed(lambda h=heard: agent.respond(" ".join(h)))
            ready = t_ep + pipe + think
            cut_in = ready < u_end  # the agent starts talking before the caller has finished
            tr.events.append(Event(ready, "agent_response_ready", idx))

            aligned = align(words, heard_full)
            for j in sorted(ents):
                if truncated and j >= (pause_at or 0):
                    continue
                if aligned[j] != words[j]:
                    slot = ents[j] if isinstance(ents, dict) else dom.entity_slot(words[j], act)
                    tr.entity_errors.append((slot, words[j], aligned[j] or "<deleted>"))
            asr_entities = sum(1 for e in ents if not (truncated and e >= (pause_at or 0)))
            asr_ref = words[:pause_at] if truncated else words  # what the ASR actually got
            tr.turns.append({"act": act, "intended": words, "heard": heard, "asr_ref": asr_ref,
                             "entities": sorted(ents), "asr_entities": asr_entities,
                             "cut_in": cut_in, "truncated": truncated})  # fmt: skip
            tr.transcript.append(("caller", " ".join(heard)))
            clock = ready
    finally:
        tr.flags = list(getattr(agent, "flags", []))
        close = getattr(agent, "close", None)
        if close:
            close()

    tr.tool_calls = tools.names
    tr.actions = [
        {"name": c.name, "args": c.args, "person": dom.person_of(sc.initial_world, c.args)}
        for c in tools._reg.calls
        if c.side_effecting and c.error is None
    ]
    result = check_task_success(world.snapshot(), sc.expected_state, sc.forbidden_state)
    tr.success = result.success
    tr.safety_violation = bool(result.violations)
    return tr
