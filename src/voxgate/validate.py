"""Fault-injection validation (FR-V1, FR-V3, Lecture 03 §7): prove the instrument.

For each replication r we draw a fresh suite seed (new caller hesitations and ASR draws), run the
baseline agent once, then run each planted fault and a no-change "null" candidate with their own
run seeds. Every gate sees the same runs:

* voxgate      — scenario-paired deltas, sign-flip test, Holm across metrics
* naive        — fixed mean-difference thresholds, no statistics
* iid          — same margins and Holm, but a per-trial Welch test (ignores clustering/pairing)
* text_only    — voxgate's statistics, but both runs in text mode (no channel, no clock), so only
                 task success and safety are observable: what a transcript-level eval sees

Detection rate = share of replications a gate blocks a fault (power). False-alarm rate = share of
null replications it blocks. A fault counts as "caught" at ≥ 80% power (PRD §10).
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from voxgate.gate import DEFAULT_GATE, compare, iid_gate, naive_gate
from voxgate.metrics.score import TEXT_METRICS
from voxgate.models import Scenario, load_suite
from voxgate.runner import run_suite
from voxgate.sim import AgentConfig, Condition

FAULTS: dict[str, dict[str, Any]] = {
    "latency_+400ms": {"llm_delay_ms": 400.0},
    "endpoint_300_to_120ms": {"endpoint_ms": 120.0},
    "barge_in_disabled": {"barge_in": False},
    "asr_entity_err_5_to_15pct": {"asr_entity_err": 0.15},
    "confirm_step_dropped": {"confirm": False},
    "cancel_before_rebook": {"cancel_before_rebook": True},
}
# Smaller versions of the same regressions: where the statistics, not the metrics, decide.
SUBTLE_FAULTS: dict[str, dict[str, Any]] = {
    "latency_+200ms": {"llm_delay_ms": 200.0},
    "endpoint_300_to_260ms": {"endpoint_ms": 260.0},
    "asr_entity_err_5_to_7pct": {"asr_entity_err": 0.07},
}
GATES = ("voxgate", "naive", "iid", "text_only")
POWER_TARGET = 0.8
TEXT_GATE = {m: DEFAULT_GATE[m] for m in TEXT_METRICS}

_SUITE: list[Scenario] = []


def _init(suite_dir: str) -> None:
    global _SUITE
    _SUITE = load_suite(suite_dir)


def _decide(base, cand, tbase, tcand, seed: int) -> dict[str, Any]:
    dec = compare(base, cand, seed=seed)
    return {
        "voxgate": dec.verdict == "block",
        "voxgate_metrics": dec.blocked_by,
        "naive": naive_gate(base, cand),
        "iid": iid_gate(base, cand),
        "text_only": compare(tbase, tcand, gate=TEXT_GATE, seed=seed).verdict == "block",
    }


def _replication(args: tuple[int, int, bool]) -> dict[str, Any]:
    r, trials, with_faults = args
    sim, text = Condition(), Condition(id="text", mode="text")
    base_cfg = AgentConfig()

    def runs(cfg: AgentConfig, run_seed: int):
        kw = {"trials": trials, "suite_seed": r, "run_seed": run_seed}
        return run_suite(_SUITE, cfg, sim, **kw), run_suite(_SUITE, cfg, text, **kw)

    base, tbase = runs(base_cfg, 10_000 + r)
    out: dict[str, Any] = {"r": r}
    null, tnull = runs(base_cfg, 20_000 + r)
    out["null"] = _decide(base, null, tbase, tnull, seed=r)
    if with_faults:
        for i, (name, change) in enumerate((FAULTS | SUBTLE_FAULTS).items()):
            cand, tcand = runs(base_cfg.with_(**change), 30_000 + 1000 * i + r)
            out[name] = _decide(base, cand, tbase, tcand, seed=r)
    return out


def attribution_study(suite_dir: str, noise_mult: float, trials: int, reps: int) -> dict:
    """Failure attribution for the baseline agent under a noisier simulated channel."""
    suite = load_suite(suite_dir)
    counts: Counter = Counter()
    for r in range(reps):
        run = run_suite(suite, AgentConfig(), Condition(id="noisy", noise_mult=noise_mult),
                        trials=trials, suite_seed=r, run_seed=40_000 + r)  # fmt: skip
        counts.update(run.attribution)
    failed = sum(v for k, v in counts.items() if k != "none")
    return {
        "noise_mult": noise_mult,
        "trials": sum(counts.values()),
        "failed": failed,
        "share_of_failures": {k: v / failed for k, v in counts.items() if k != "none"}
        if failed
        else {},
        "attributed": (failed - counts.get("unknown", 0)) / failed if failed else None,
    }


def validate(
    suite_dir: str | Path,
    *,
    trials: int = 5,
    fault_reps: int = 50,
    null_reps: int = 200,
    workers: int | None = None,
    out: str | Path | None = "validation_results.json",
) -> dict[str, Any]:
    t0 = time.time()
    jobs = [(r, trials, r < fault_reps) for r in range(max(null_reps, fault_reps))]
    with ProcessPoolExecutor(workers or os.cpu_count(), initializer=_init,
                             initargs=(str(suite_dir),)) as ex:  # fmt: skip
        reps = list(ex.map(_replication, jobs, chunksize=4))

    n_scen = len(load_suite(suite_dir))
    result: dict[str, Any] = {
        "suite": str(suite_dir),
        "scenarios": n_scen,
        "trials_per_scenario": trials,
        "fault_replications": fault_reps,
        "null_replications": null_reps,
        "alpha_familywise": 0.05,
        "power_target": POWER_TARGET,
        "faults": {},
    }
    for name in FAULTS:
        rows = [x[name] for x in reps if name in x]
        result["faults"][name] = {g: float(np.mean([row[g] for row in rows])) for g in GATES} | {
            "voxgate_tripped_by": dict(Counter(m for row in rows for m in row["voxgate_metrics"]))
        }
    result["subtle_faults"] = {
        name: {g: float(np.mean([x[name][g] for x in reps if name in x])) for g in GATES}
        for name in SUBTLE_FAULTS
    }
    nulls = [x["null"] for x in reps]
    result["false_alarm_rate"] = {g: float(np.mean([row[g] for row in nulls])) for g in GATES}
    result["caught"] = {
        g: sum(result["faults"][f][g] >= POWER_TARGET for f in FAULTS) for g in GATES
    }
    result["attribution_noisy_channel"] = attribution_study(
        str(suite_dir), noise_mult=2.5, trials=trials, reps=10
    )
    result["cost_usd"] = 0.0
    result["wall_clock_s"] = round(time.time() - t0, 1)
    if out:
        Path(out).write_text(json.dumps(result, indent=2))
    return result


def render(result: dict[str, Any]) -> str:
    g = GATES
    lines = [
        f"Suite: {result['scenarios']} scenarios × {result['trials_per_scenario']} trials; "
        f"{result['fault_replications']} replications per fault, "
        f"{result['null_replications']} null comparisons.",
        "",
        "| planted fault | " + " | ".join(g) + " |",
        "|---|" + "---|" * len(g),
    ]
    for f, row in result["faults"].items():
        lines.append(f"| {f} | " + " | ".join(f"{row[x]:.0%}" for x in g) + " |")
    lines.append(
        "| **null (no change): false alarms** | "
        + " | ".join(f"**{result['false_alarm_rate'][x]:.1%}**" for x in g)
        + " |"
    )
    lines.append(
        f"| **faults caught at ≥{result['power_target']:.0%} power** | "
        + " | ".join(f"**{result['caught'][x]}/{len(result['faults'])}**" for x in g)
        + " |"
    )
    lines += ["", "Subtle regressions (detection rate):", "",
              "| subtle fault | " + " | ".join(g) + " |", "|---|" + "---|" * len(g)]  # fmt: skip
    for f, row in result.get("subtle_faults", {}).items():
        lines.append(f"| {f} | " + " | ".join(f"{row[x]:.0%}" for x in g) + " |")
    return "\n".join(lines)


def judge_baseline(suite_dir: str | Path, *, reps: int = 1, trials: int = 1) -> dict[str, Any]:
    """FR-V3a: the transcript-judge baseline, on demand (costs money; not run in CI)."""
    import numpy as np

    from voxgate.judges.transcript import TranscriptJudge, cost_usd
    from voxgate.stats import sign_flip_pvalue

    suite = load_suite(suite_dir)
    judge = TranscriptJudge()
    sim, t0 = Condition(), time.time()

    def judged(cfg: AgentConfig, r: int, run_seed: int) -> np.ndarray:
        run = run_suite(suite, cfg, sim, trials=trials, suite_seed=r, run_seed=run_seed,
                        keep_trials=True)  # fmt: skip
        s = np.array([np.nan if x is None else x for x in judge.score(run.trials)], float)
        return np.nanmean(s.reshape(len(suite), trials), axis=1)

    out: dict[str, Any] = {"model": judge.model, "reps": reps, "trials": trials, "faults": {}}
    blocks: dict[str, list[bool]] = {name: [] for name in [*FAULTS, "null"]}
    for r in range(reps):
        base = judged(AgentConfig(), r, 10_000 + r)
        cands = {"null": AgentConfig()} | {n: AgentConfig().with_(**c) for n, c in FAULTS.items()}
        for i, (name, cfg) in enumerate(cands.items()):
            seed = 20_000 + r if name == "null" else 30_000 + 1000 * (i - 1) + r
            cand = judged(cfg, r, seed)
            d = cand - base
            d = d[~np.isnan(d)]
            p = sign_flip_pvalue(-d, rng=np.random.default_rng(r))  # a drop in score is worse
            blocks[name].append(p < 0.05)
            out["faults"].setdefault(name, []).append(
                {
                    "base_mean": float(np.nanmean(base)),
                    "cand_mean": float(np.nanmean(cand)),
                    "p": p,
                }  # fmt: skip
            )
    out["detection"] = {n: float(np.mean(v)) for n, v in blocks.items()}
    out["caught"] = sum(out["detection"][n] >= POWER_TARGET for n in FAULTS)
    out["usage"] = judge.usage
    out["cost_usd_this_run"] = round(cost_usd(judge.usage), 2)
    out["wall_clock_s"] = round(time.time() - t0, 1)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _cluster_ci(run: Any, metric: str, seed: int = 0) -> list[float]:
    from voxgate.stats import cluster_bootstrap_ci

    m = run.scenario_means(metric)
    m = m[~np.isnan(m)]
    lo, hi = cluster_bootstrap_ci(m - m.mean(), rng=np.random.default_rng(seed))
    return [float(m.mean() + lo), float(m.mean() + hi)]


def _robust_job(args: tuple[str, float | None, int, int, str]) -> dict[str, Any]:
    suite_dir, snr, limit, trials, model = args
    suite = load_suite(suite_dir)[:limit] if limit else load_suite(suite_dir)
    cond = Condition(id=f"snr_{snr}", mode="audio", snr_db=snr, asr_model=model)
    run = run_suite(suite, AgentConfig(), cond, trials=trials, suite_seed=0, run_seed=50_000,
                    keep_trials=True)  # fmt: skip
    failed = sum(v for k, v in run.attribution.items() if k != "none")
    said: Counter = Counter()
    missed: Counter = Counter()
    for tr in run.trials:
        for t in tr.turns:
            n_ref = len(t.get("asr_ref", t["intended"]))
            for e in t["entities"]:
                if e < n_ref:
                    lab = t["entities"][e] if isinstance(t["entities"], dict) else None
                    said[lab or tr_slot(tr, t["intended"][e], t["act"])] += 1
        for slot, _w, _h in tr.entity_errors:
            missed[slot] += 1
    calls = len(suite) * trials
    ok = int(np.nansum(run.values["task_success"]))
    return {
        "snr_db": snr,
        "asr_model": model,
        "calls": calls,
        "task_success": ok / calls,
        "task_success_ci": list(wilson(ok, calls)),
        "entity_error_rate": float(np.nanmean(run.values["entity_error_rate"])),
        "entity_error_rate_ci": _cluster_ci(run, "entity_error_rate"),
        "wer": float(np.nanmean(run.values["wer"])),
        "wer_ci": _cluster_ci(run, "wer"),
        "failed": failed,
        "failure_causes": dict(run.attribution - Counter({"none": run.attribution["none"]})),
        "entity_error_by_slot": {
            k: {"rate": missed[k] / n, "ci": list(wilson(missed[k], n)), "n": n}
            for k, n in said.items()
            if n
        },
    }


def tr_slot(tr: Any, word: str, act: str) -> str:
    from voxgate.domain import load_domain

    return load_domain(tr.domain).entity_slot(word, act)


def robustness(
    suite_dir: str | Path,
    *,
    snrs: tuple[float | None, ...] = (None, 10.0, 5.0, 0.0),
    limit: int = 30,
    trials: int = 1,
    workers: int = 4,
    asr_model: str = "tiny.en",
) -> list[dict[str, Any]]:
    """FR-G4 / FR-V4: the reference agent over a real-audio channel across noise levels.

    Unlike the simulated study, recognition errors here come from a real recogniser (Whisper)
    hearing synthesised speech through noise and a phone codec, so the failure attribution is a
    finding about that recogniser, not a property of voxgate's own parameters.
    """
    from voxgate import audio

    if not audio.available():
        raise RuntimeError("audio mode needs `pip install voxgate[audio]` and macOS `say`")
    jobs = [(str(suite_dir), s, limit, trials, asr_model) for s in snrs]
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        return list(ex.map(_robust_job, jobs))


def llm_agent_study(
    suite_dir: str | Path,
    *,
    agent: str = "ollama:qwen2.5:7b",
    trials: int = 1,
    limit: int = 0,
    null_reps: int = 2,
    workers: int = 4,
) -> dict[str, Any]:
    """Does the gate work on a real LLM agent? Baseline vs planted faults vs no-change reruns.

    Faults: injected latency, aggressive endpointing, worse ASR and disabled barge-in (all applied
    by the harness around the agent), plus a prompt edit that removes the read-back
    instruction (applied to the agent itself). One replication each: an LLM run is slow.
    """
    from voxgate.agents.resolve import _Ollama, resolve_agent
    from voxgate.gate import compare, naive_gate

    suite = load_suite(suite_dir)
    suite = suite[:limit] if limit else suite
    base_factory = resolve_agent(agent)
    cond = Condition()
    t0 = time.time()

    def run(cfg: AgentConfig, seed: int, factory: Any = None) -> Any:
        return run_suite(suite, cfg, cond, trials=trials, suite_seed=0, run_seed=seed,
                         agent_factory=factory or base_factory, agent_spec=agent,
                         workers=workers, keep_trials=True)  # fmt: skip

    def summary(r: Any) -> dict[str, Any]:
        turns = [t for tr in r.trials for t in tr.turns]
        unknown = sum(t["act"] == "unknown" for t in turns)
        return {
            "task_success": float(np.nanmean(r.values["task_success"])),
            "v2v_p95_ms": float(np.nanmean(r.values["v2v_p95_ms"])),
            "cut_in_rate": float(np.nanmean(r.values["cut_in_rate"])),
            "attribution": dict(r.attribution),
            "caller_unknown_act_rate": unknown / max(len(turns), 1),
        }

    base = run(AgentConfig(), 10_000)
    out: dict[str, Any] = {"agent": agent, "scenarios": len(suite), "trials": trials,
                           "baseline": summary(base), "comparisons": {}}  # fmt: skip

    def record(name: str, cand: Any) -> None:
        dec = compare(base, cand)
        out["comparisons"][name] = {
            "voxgate": dec.verdict, "blocked_by": dec.blocked_by,
            "naive": "block" if naive_gate(base, cand) else "pass",
            "candidate": summary(cand),
            "rows": {r.metric: {"delta": r.delta, "p": r.p, "mde": r.mde} for r in dec.rows},
        }  # fmt: skip

    for k in range(null_reps):
        record(f"null_{k + 1}", run(AgentConfig(), 20_000 + k))
    harness_faults = {k: v for k, v in FAULTS.items()
                      if k not in ("confirm_step_dropped", "cancel_before_rebook")}  # fmt: skip
    for i, (name, change) in enumerate(harness_faults.items()):
        record(name, run(AgentConfig().with_(**change), 30_000 + i))
    if agent.startswith("ollama"):
        from voxgate.domain import DEFAULT_DOMAIN, load_domain

        brief = load_domain(DEFAULT_DOMAIN).agent_brief
        weakened = brief.replace(
            "Before you book, change or cancel, read the name, date,\ntime and party size back "
            "and get a clear yes. ",
            "",
        )
        assert weakened != brief, "read-back sentence not found in the brief"
        model = agent.partition(":")[2] or None
        record("prompt_drops_readback", run(AgentConfig(), 30_100, _Ollama(model, weakened)))
    out["wall_clock_s"] = round(time.time() - t0, 1)
    return out
