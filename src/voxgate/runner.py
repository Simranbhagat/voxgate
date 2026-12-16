"""Run a suite: scenarios × trials under one agent config and channel condition."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from voxgate.metrics.score import METRICS, attribute, score
from voxgate.models import Scenario, suite_hash
from voxgate.sim import AgentConfig, AgentFactory, Condition, Trial, run_trial


@dataclass
class Run:
    agent: AgentConfig
    condition: Condition
    run_seed: int
    scenario_ids: list[str]
    # metric -> array[n_scenarios, n_trials] (NaN where a metric doesn't apply)
    values: dict[str, np.ndarray]
    attribution: Counter = field(default_factory=Counter)
    trials: list[Trial] = field(default_factory=list)
    suite_hash: str = ""
    agent_spec: str = "rule"
    trials_per_scenario: int = 0
    suite_seed: int = 0
    clock: str = "simulated"
    run_id: str = ""

    def scenario_means(self, metric: str) -> np.ndarray:
        """Per-scenario mean over trials: the cluster-level statistic (NaN if not applicable)."""
        v = self.values[metric]
        with np.errstate(invalid="ignore"):
            ok = ~np.isnan(v)
            return np.where(ok.any(1), np.nansum(v, 1) / np.maximum(ok.sum(1), 1), np.nan)


def run_suite(
    scenarios: list[Scenario],
    agent: AgentConfig,
    condition: Condition,
    *,
    trials: int = 5,
    suite_seed: int = 0,
    run_seed: int = 0,
    keep_trials: bool = False,
    agent_factory: AgentFactory | None = None,
    agent_spec: str = "rule",
    workers: int = 1,
) -> Run:
    values = {m: np.full((len(scenarios), trials), np.nan) for m in METRICS}
    attribution: Counter = Counter()
    jobs = [(i, k) for i in range(len(scenarios)) for k in range(trials)]

    def one(job: tuple[int, int]) -> Trial:
        i, k = job
        return run_trial(scenarios[i], agent, condition, trial=k, suite_seed=suite_seed,
                         run_seed=run_seed, agent_factory=agent_factory)  # fmt: skip

    if workers > 1:  # for wall-clock agents (network-bound); simulated ones are CPU-bound
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(one, jobs))
    else:
        results = [one(j) for j in jobs]
    kept: list[Trial] = []
    clock = "simulated"
    for (i, k), tr in zip(jobs, results, strict=True):
        for m, x in score(tr).items():
            values[m][i, k] = x
        attribution[attribute(tr)] += 1
        clock = "wall" if tr.clock == "wall" else clock
        if keep_trials:
            kept.append(tr)
    return Run(
        agent, condition, run_seed, [s.id for s in scenarios], values, attribution, kept,
        suite_hash=suite_hash(scenarios), agent_spec=agent_spec, trials_per_scenario=trials,
        suite_seed=suite_seed, clock=clock,
    )  # fmt: skip
