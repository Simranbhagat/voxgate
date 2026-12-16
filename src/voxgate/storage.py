"""Run store: one DuckDB file per project (ERD). Execution is append-only; results are derived.

Stored per run: the config, suite hash, seeds and clock kind; per trial: outcome, transcript,
tool actions, events; and every metric value. A stored run can be reloaded and compared later,
so CI can compare a PR against the last main-branch run instead of re-running the baseline.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from voxgate import __version__
from voxgate.config import AgentConfig, Condition
from voxgate.metrics.score import METRICS, attribute
from voxgate.runner import Run

DEFAULT_DB = Path(".voxgate/voxgate.duckdb")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id VARCHAR PRIMARY KEY, suite_hash VARCHAR, suite_path VARCHAR, agent_spec VARCHAR,
  config JSON, condition JSON, trials_per_scenario INTEGER, suite_seed BIGINT, run_seed BIGINT,
  clock VARCHAR, harness_version VARCHAR, git_sha VARCHAR, label VARCHAR, created_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS trials (
  run_id VARCHAR, scenario_id VARCHAR, trial INTEGER, success BOOLEAN, safety_violation BOOLEAN,
  end_reason VARCHAR, attribution VARCHAR, transcript JSON, actions JSON, flags JSON, events JSON
);
CREATE TABLE IF NOT EXISTS metric_values (
  run_id VARCHAR, scenario_id VARCHAR, trial INTEGER, metric VARCHAR, value DOUBLE
);
CREATE TABLE IF NOT EXISTS comparisons (
  comparison_id VARCHAR PRIMARY KEY, base_run VARCHAR, cand_run VARCHAR, verdict VARCHAR,
  gate JSON, alpha DOUBLE, rows JSON, created_at TIMESTAMP
);
"""


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()  # fmt: skip
    except Exception:
        return ""


class Store:
    def __init__(self, path: str | Path = DEFAULT_DB):
        import duckdb

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.path))
        self.con.execute(SCHEMA)

    def close(self) -> None:
        self.con.close()

    def save_run(self, run: Run, *, suite_path: str = "", label: str = "") -> str:
        run_id = run.run_id or uuid.uuid4().hex[:10]
        run.run_id = run_id
        self.con.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [run_id, run.suite_hash, suite_path, run.agent_spec, json.dumps(run.agent.as_dict()),
             json.dumps(asdict(run.condition)), run.trials_per_scenario, run.suite_seed,
             run.run_seed, run.clock, __version__, _git_sha(), label,
             dt.datetime.now(dt.UTC).replace(tzinfo=None)],
        )  # fmt: skip
        rows = []
        for i, sid in enumerate(run.scenario_ids):
            for k in range(run.trials_per_scenario):
                for m in METRICS:
                    v = run.values[m][i, k]
                    rows.append((run_id, sid, k, m, None if np.isnan(v) else float(v)))
        self.con.executemany("INSERT INTO metric_values VALUES (?,?,?,?,?)", rows)
        if run.trials:
            self.con.executemany(
                "INSERT INTO trials VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(run_id, t.scenario_id, t.trial, t.success, t.safety_violation, t.end_reason,
                  attribute(t), json.dumps(t.transcript), json.dumps(t.actions, default=str),
                  json.dumps(t.flags), json.dumps([asdict(e) for e in t.events]))
                 for t in run.trials],
            )  # fmt: skip
        return run_id

    def load_run(self, run_id: str) -> Run:
        row = self.con.execute(
            "SELECT run_id, suite_hash, agent_spec, config, condition, trials_per_scenario, "
            "suite_seed, run_seed, clock FROM runs WHERE run_id LIKE ? || '%'",
            [run_id],
        ).fetchall()
        if len(row) != 1:
            raise KeyError(f"run {run_id!r}: {'not found' if not row else 'ambiguous prefix'}")
        rid, shash, spec, cfg, cond, n_trials, sseed, rseed, clock = row[0]
        vals = self.con.execute(
            "SELECT scenario_id, trial, metric, value FROM metric_values WHERE run_id = ? "
            "ORDER BY scenario_id, trial", [rid]
        ).fetchall()  # fmt: skip
        sids = sorted({v[0] for v in vals})
        idx = {s: i for i, s in enumerate(sids)}
        values = {m: np.full((len(sids), n_trials), np.nan) for m in METRICS}
        for sid, k, m, v in vals:
            if m in values and v is not None:
                values[m][idx[sid], k] = v
        attrib = Counter(dict(self.con.execute(
            "SELECT attribution, count(*) FROM trials WHERE run_id = ? GROUP BY 1", [rid]
        ).fetchall()))  # fmt: skip
        return Run(
            AgentConfig(**json.loads(cfg)), Condition(**json.loads(cond)), rseed, sids, values,
            attrib, suite_hash=shash, agent_spec=spec, trials_per_scenario=n_trials,
            suite_seed=sseed, clock=clock, run_id=rid,
        )  # fmt: skip

    def list_runs(self, limit: int = 20) -> list[tuple[Any, ...]]:
        return self.con.execute(
            "SELECT r.run_id, r.created_at, r.agent_spec, r.label, r.suite_hash, r.clock, "
            "avg(m.value) FILTER (WHERE m.metric = 'task_success') AS task_success "
            "FROM runs r LEFT JOIN metric_values m USING (run_id) GROUP BY ALL "
            "ORDER BY r.created_at DESC LIMIT ?", [limit]
        ).fetchall()  # fmt: skip

    def save_comparison(self, base: str, cand: str, decision: Any, gate: dict, alpha: float) -> str:
        cid = uuid.uuid4().hex[:10]
        self.con.execute(
            "INSERT INTO comparisons VALUES (?,?,?,?,?,?,?,?)",
            [cid, base, cand, decision.verdict, json.dumps(gate), alpha,
             json.dumps([asdict(r) for r in decision.rows], default=str),
             dt.datetime.now(dt.UTC).replace(tzinfo=None)],
        )  # fmt: skip
        return cid
