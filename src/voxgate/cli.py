"""voxgate command line: run, compare, runs, inspect, validate."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown

app = typer.Typer(add_completion=False, help="Measured, not judged: a voice-agent eval harness.")
console = Console()
DEFAULT_SUITE = Path("reservations")  # built-in suite; or any directory of scenario YAML


def _cfg(changes: list[str]):
    from voxgate.config import AgentConfig

    kw = {}
    for c in changes:
        if "=" not in c:
            raise typer.BadParameter(f"--set expects key=value, got {c!r}")
        k, v = c.split("=", 1)
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
    try:
        return AgentConfig().with_(**kw)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _suite(path: Path):
    from voxgate.models import load_suite

    try:
        return load_suite(path)
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--suite") from exc


AGENT_HELP = "agent: rule | claude[:model] | ollama[:model] | ws://host:port | module:factory"


def _print_run(r) -> None:
    import numpy as np

    for m, v in r.values.items():
        mean = float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")
        console.print(f"  {m:18s} {mean:.4f}")
    console.print(f"  attribution        {dict(r.attribution)}")


@app.command()
def run(
    suite: Path = DEFAULT_SUITE,
    agent: str = typer.Option("rule", help=AGENT_HELP),
    set: list[str] = typer.Option([], help="config override, e.g. endpoint_ms=120"),
    trials: int = 5,
    seed: int = typer.Option(0, help="suite seed: callers and channel"),
    run_seed: int = typer.Option(0, help="agent-side randomness"),
    noise: float = 1.0,
    mode: str = "simulated",
    workers: int = typer.Option(1, help="parallel calls (use >1 for network agents)"),
    save: bool = typer.Option(True, help="store the run in the project database"),
    label: str = "",
    db: Path = typer.Option(Path(".voxgate/voxgate.duckdb")),
) -> None:
    """Run an agent over the suite, print metric means, and store the run."""
    from voxgate.agents.resolve import resolve_agent
    from voxgate.config import Condition
    from voxgate.runner import run_suite

    r = run_suite(_suite(suite), _cfg(set), Condition(mode=mode, noise_mult=noise),
                  trials=trials, suite_seed=seed, run_seed=run_seed,
                  agent_factory=resolve_agent(agent), agent_spec=agent, workers=workers,
                  keep_trials=save)  # fmt: skip
    _print_run(r)
    if save:
        from voxgate.storage import Store

        store = Store(db)
        rid = store.save_run(r, suite_path=str(suite), label=label)
        store.close()
        console.print(f"\nrun [bold]{rid}[/bold] saved (suite {r.suite_hash}, clock {r.clock})")


@app.command()
def compare(
    suite: Path = DEFAULT_SUITE,
    base_run: str = typer.Option("", help="stored run id (prefix ok) to use as baseline"),
    cand_run: str = typer.Option("", help="stored run id (prefix ok) to use as candidate"),
    base_agent: str = typer.Option("rule", help=AGENT_HELP),
    cand_agent: str = typer.Option("rule", help=AGENT_HELP),
    base: list[str] = typer.Option([], help="baseline config override"),
    cand: list[str] = typer.Option([], help="candidate config override"),
    trials: int = 5,
    seed: int = 0,
    workers: int = 1,
    gate: Path | None = typer.Option(None, help="gate config YAML (metrics, margins, alpha)"),
    summary: Path | None = typer.Option(None, help="write the PR-comment markdown here"),
    db: Path = typer.Option(Path(".voxgate/voxgate.duckdb")),
) -> None:
    """Compare a baseline and a candidate; exit 1 if the gate blocks (for CI)."""
    from voxgate.agents.resolve import resolve_agent
    from voxgate.config import Condition
    from voxgate.gate import compare as cmp
    from voxgate.gate import load_gate, summary_markdown
    from voxgate.runner import run_suite
    from voxgate.storage import Store

    store = Store(db)
    gate_cfg, alpha = load_gate(str(gate) if gate else None)
    scenarios = None

    def get(run_id: str, agent: str, changes: list[str], run_seed: int):
        nonlocal scenarios
        if run_id:
            return store.load_run(run_id)
        scenarios = scenarios or _suite(suite)
        r = run_suite(scenarios, _cfg(changes), Condition(), trials=trials, suite_seed=seed,
                      run_seed=run_seed, agent_factory=resolve_agent(agent), agent_spec=agent,
                      workers=workers, keep_trials=True)  # fmt: skip
        store.save_run(r, suite_path=str(suite))
        return r

    b = get(base_run, base_agent, base, 1)
    c = get(cand_run, cand_agent, cand, 2)
    try:
        dec = cmp(b, c, gate=gate_cfg, alpha=alpha, seed=seed)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2) from exc
    store.save_comparison(b.run_id, c.run_id, dec, gate_cfg, alpha)
    store.close()
    md = summary_markdown(dec) + f"\n\nbase run `{b.run_id}` · candidate run `{c.run_id}`"
    if summary:
        summary.write_text(md)
    console.print(Markdown(md))
    raise typer.Exit(1 if dec.verdict == "block" else 0)


@app.command()
def runs(limit: int = 20, db: Path = typer.Option(Path(".voxgate/voxgate.duckdb"))) -> None:
    """List stored runs, newest first."""
    from voxgate.storage import Store

    store = Store(db)
    for rid, ts, spec, label, shash, clock, ts_ok in store.list_runs(limit):
        ok = f"{ts_ok:.3f}" if ts_ok is not None else "  -  "
        console.print(f"{rid}  {ts:%Y-%m-%d %H:%M}  {spec:12s} {clock:9s} suite {shash}  "
                      f"task_success {ok}  {label}")  # fmt: skip
    store.close()


@app.command()
def validate(
    suite: Path = DEFAULT_SUITE,
    trials: int = 5,
    fault_reps: int = 50,
    null_reps: int = 200,
    out: Path = Path("validation_results.json"),
    judge: bool = typer.Option(False, help="also run the LLM-judge baseline (costs $)"),
) -> None:
    """Fault-injection study: detection and false-alarm rates for voxgate and the baselines."""
    from voxgate.models import resolve_suite
    from voxgate.validate import judge_baseline, render
    from voxgate.validate import validate as run_validation

    _suite(suite)
    suite = resolve_suite(suite)

    res = run_validation(suite, trials=trials, fault_reps=fault_reps, null_reps=null_reps, out=None)
    if judge:
        res["judge_baseline"] = judge_baseline(suite)
    out.write_text(json.dumps(res, indent=2))
    console.print(Markdown(render(res)))
    a = res["attribution_noisy_channel"]
    console.print(f"\nattribution (simulated noisy channel): {a['share_of_failures']}")
    if judge:
        j = res["judge_baseline"]
        n = len(j["detection"]) - 1
        console.print(f"LLM judge: caught {j['caught']}/{n}, ")
        console.print(f"null blocked={j['detection']['null']:.0%}, ${j['cost_usd_this_run']}")
    console.print(f"\nwall clock {res['wall_clock_s']} s, cost $0 — written to {out}")


@app.command()
def inspect(
    scenario: str = typer.Argument(..., help="scenario id, e.g. reservations.book.03"),
    suite: Path = DEFAULT_SUITE,
    trial: int = 0,
    seed: int = 0,
    run_seed: int = 0,
    set: list[str] = typer.Option([], help="agent config override, e.g. endpoint_ms=120"),
    agent: str = typer.Option("rule", help=AGENT_HELP),
) -> None:
    """Replay one simulated call: what was said vs heard, cut-ins, timing, outcome."""
    from voxgate.config import Condition
    from voxgate.metrics.score import attribute, score
    from voxgate.sim import run_trial

    sc = next((s for s in _suite(suite) if s.id == scenario), None)
    if sc is None:
        raise typer.BadParameter(f"no scenario {scenario!r} in {suite}")
    from voxgate.agents.resolve import resolve_agent

    tr = run_trial(sc, _cfg(set), Condition(), trial=trial, suite_seed=seed, run_seed=run_seed,
                   agent_factory=resolve_agent(agent))  # fmt: skip
    console.print(f"[bold]{sc.id}[/bold]  {sc.goal}")
    times = {(e.turn, e.kind): e.t for e in tr.events}
    agent_lines = [x for who, x in tr.transcript if who == "agent"]
    for i, t in enumerate(tr.turns):
        t_a = times[(i, "agent_audio_start")] / 1000
        console.print(f"[dim]{t_a:6.2f}s[/dim] AGENT  {agent_lines[i]}")
        if (i, "barge_in") in times:
            t_b = times[(i, "barge_in")] / 1000
            console.print(f"[dim]{t_b:6.2f}s[/dim] [yellow]caller barges in[/yellow]")
        u_end = times[(i, "user_speech_end")]
        said, heard = " ".join(t["intended"]), " ".join(t["heard"])
        console.print(
            f"[dim]{times[(i, 'user_speech_start')] / 1000:6.2f}s[/dim] CALLER said : {said}"
        )
        if heard != said:
            console.print(f"         [red]agent heard: {heard}[/red]")
        gap = times[(i, "agent_response_ready")] - u_end
        tag = "[red]CUT-IN[/red]" if t["cut_in"] else f"reply after {gap:.0f} ms"
        console.print(f"         {tag}")
    m = score(tr)
    console.print(
        f"\n[bold]{'SUCCESS' if tr.success else 'FAIL'}[/bold] ({tr.end_reason}); "
        f"cause: {attribute(tr)}; tools: {', '.join(tr.tool_calls)}"
    )
    console.print({k: round(v, 3) for k, v in m.items()})


@app.command()
def robustness(
    suite: Path = DEFAULT_SUITE,
    snr: list[str] = typer.Option(["clean", "10", "5", "0"], help="SNRs in dB ('clean' = none)"),
    limit: int = typer.Option(30, help="first N scenarios (audio mode is slow)"),
    trials: int = 1,
    asr_model: str = typer.Option("tiny.en", help="faster-whisper model: tiny.en, base.en, ..."),
    out: Path = Path("robustness_results.json"),
) -> None:
    """Real-audio robustness curve: task success and failure causes by noise level."""
    from voxgate.models import resolve_suite
    from voxgate.validate import robustness as study

    _suite(suite)
    suite = resolve_suite(suite)

    snrs = tuple(None if x == "clean" else float(x) for x in snr)
    rows = study(suite, snrs=snrs, limit=limit, trials=trials, asr_model=asr_model)
    out.write_text(json.dumps(rows, indent=2))
    console.print("| SNR | calls | task success | entity err | WER | misheard by slot | causes |")
    console.print("|---|---|---|---|---|---|---|")
    for r in rows:
        snr_s = "clean" if r["snr_db"] is None else f"{r['snr_db']:g} dB"
        console.print(
            f"| {snr_s} | {r['calls']} | {r['task_success']:.0%} | "
            f"{r['entity_error_rate']:.1%} | {r['wer']:.1%} | "
            + ", ".join(
                f"{k} {v['rate']:.0%}" for k, v in sorted(r["entity_error_by_slot"].items())
            )
            + f" | {r['failure_causes']} |"
        )
    console.print(f"written to {out}")


@app.command(name="llm-study")
def llm_study(
    suite: Path = DEFAULT_SUITE,
    agent: str = typer.Option("ollama:qwen2.5:7b", help=AGENT_HELP),
    trials: int = 1,
    limit: int = typer.Option(0, help="first N scenarios (0 = all)"),
    workers: int = 4,
    out: Path = Path("llm_agent_results.json"),
) -> None:
    """Gate a real LLM agent: baseline vs planted faults vs no-change reruns."""
    from voxgate.models import resolve_suite
    from voxgate.validate import llm_agent_study

    _suite(suite)
    res = llm_agent_study(resolve_suite(suite), agent=agent, trials=trials, limit=limit,
                          workers=workers)  # fmt: skip
    out.write_text(json.dumps(res, indent=2))
    b = res["baseline"]
    console.print(f"baseline: task success {b['task_success']:.0%}, p95 {b['v2v_p95_ms']:.0f} ms, "
                  f"caller misread {b['caller_unknown_act_rate']:.1%} of agent turns")  # fmt: skip
    for name, cmp in res["comparisons"].items():
        console.print(f"  {name:28s} voxgate {cmp['voxgate']:5s} {cmp['blocked_by']}  "
                      f"naive {cmp['naive']}")  # fmt: skip
    console.print(f"wall clock {res['wall_clock_s']} s — written to {out}")


if __name__ == "__main__":
    app()
