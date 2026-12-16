# voxgate — Product Requirements Document

| | |
|---|---|
| **Status** | v0.1: M0–M4 shipped in simulated mode (2026-12). M5–M7 open. |
| **Owner** | Simran Bhagat |
| **Created** | 2026-11-26 |
| **Name** | `voxgate` (working name; confirm the PyPI / GitHub name is free before M0 ends) |
| **License** | MIT |
| **Sibling project** | [evalgate](../../evalgate): the statistics core is reused |

---

## 1. One-liner

**voxgate is an open-source evaluation harness for voice agents that simulates callers through a
realistic audio channel and measures task success, speech accuracy and turn-taking against known
ground truth. LLM judges are not the primary signal. It blocks a pull request only on a
statistically significant regression.**

Resume line template, filled in by the M4 validation run (do not invent the numbers):

> **voxgate** — github.com/<account>/voxgate — open-source voice-agent eval harness; catches
> **X/7 planted regressions (latency, cut-ins, barge-in, ASR, task) at Y% false-alarm rate**,
> fully offline.

## 2. Problem

Teams shipping voice agents evaluate them in one of three ways. Each has a gap:

1. **Manual test calls.** Slow and unrepeatable, and nobody calls 500 times per PR.
2. **Text-only evals** (typed transcripts into the LLM). These miss mishearing, cut-ins, dead air,
   barge-in and noise robustness: six of the eight failure classes in Lecture 01 §4.
3. **LLM-as-judge on the transcript** ("rate this call 1–10"). Noisy, biased, uncalibrated and
   blind to timing. It also can't say *which* component failed.

There's no simple, open, offline tool that answers: *"Did this change make my voice agent worse,
by how much, in which layer, and is the difference real or noise?"*

## 3. Product principles

1. **Measured, not judged.** In simulation we author the caller, so we own the ground truth. Every
   metric that *can* be computed exactly against it, must be. Priority order: exact measurement →
   state checks → rule checks → calibrated judge (Lecture 02 §0).
2. **An LLM judge never gates alone.** It may be one input and must report κ against human labels.
3. **Prove the instrument.** The harness ships fault-injection validation that measures its own
   detection rate and false-alarm rate. The README numbers come from a script, not from claims.
4. **Offline by default.** The full test suite and validation run with no API keys, no network
   and no GPU. Real audio uses local models (Piper TTS, faster-whisper).
5. **Reproducible.** Scenarios, channel conditions, normalisers and judges are content-hashed and
   version-locked. Every trial has a seed.
6. **Framework-agnostic.** The agent is a black box behind a small adapter interface.

## 4. Users

| Persona | Need | Key story |
|---|---|---|
| **Voice-agent engineer** (primary) | Know whether a prompt, model, endpointing or ASR change is safe to merge | "I changed the endpoint threshold. Show me the latency vs cut-in trade-off, and block the PR if cut-ins rose significantly." |
| **ML / platform lead** | Compare vendors (STT, LLM, TTS) on *their own* scenarios | "Run the same 60 scenarios over 4 noise conditions against two ASR vendors and give me a robustness curve with CIs." |
| **Reviewer / hiring manager** (portfolio) | Judge whether the author understands evals | Reads the README, runs `voxgate validate`, and sees the numbers reproduce in under a minute. |

## 5. Goals and non-goals

**Goals (v1.0)**
- G1. Run multi-turn simulated calls against an agent in text, simulated-channel and real-audio
  modes.
- G2. Compute exact metrics: task success (state), tool-call accuracy, WER, entity error rate,
  voice-to-voice latency percentiles, cut-in rate, barge-in stop latency, dead-air rate, pass^k.
- G3. Attribute each failed trial to a layer (ASR / LLM / flow) automatically.
- G4. Compare two runs with cluster-bootstrap CIs and permutation tests, and gate in CI.
- G5. Ship fault-injection validation with published detection and false-alarm rates.
- G6. Publish: public GitHub repo, PyPI package, README with reproducible numbers, example agent,
  CI workflow example.

**Non-goals (v1.0)**
- Not a voice-agent framework, and no hosted SaaS or dashboard server.
- Not a production call-monitoring tool (no live-traffic analytics).
- No speaker emotion or prosody quality scoring beyond an optional advisory judge.
- No ASR/TTS model training.
- No multi-party calls (exactly one caller and one agent).

## 6. Functional requirements

### 6.1 Scenarios (`FR-S`)
- **FR-S1** Scenarios are YAML: persona, goal, caller facts, critical entities (typed), opening
  line, caller policy (scripted turns and/or LLM persona), scripted interruptions, initial world
  state, expected end state, forbidden state, expected tool calls, max turns.
- **FR-S2** A **suite** = scenarios + channel conditions + normaliser version, content-hashed.
  Editing a suite under an existing version is a hard error (as in evalgate).
- **FR-S3** Ship at least one neutral example domain (restaurant reservations, 30+ scenarios) including
  hard cases: similar-sounding dates, spelled names, corrections ("no, the 16th"), interruptions.

### 6.2 Caller simulator (`FR-U`)
- **FR-U1** A **scripted** caller: deterministic turns with branching on simple agent-intent
  matches. Default for gating.
- **FR-U2** An **LLM persona** caller (optional extra) for open-ended exploration. Every LLM
  caller turn is logged, and its facts are constrained to the scenario's declared facts.
- **FR-U3** **Simulator sanity checks**: flag trials where the caller leaked facts it shouldn't
  know, contradicted its own facts, or ended early. These trials are excluded and counted, never
  silently scored.

### 6.3 Channel (`FR-C`)
- **FR-C1** `text` mode: no channel. Fastest; LLM-layer regressions only.
- **FR-C2** `simulated` mode: seeded text-corruption model with target WER, entity-weighted error
  rates, and a timing model (configurable speaking rate, ASR/LLM/TTS latency distributions).
- **FR-C3** `audio` mode: TTS (Piper) → noise mix at exact SNR → optional 8 kHz μ-law codec →
  the agent receives audio. Noise clips are bundled under a permissive license or downloaded with
  a checksum.
- **FR-C4** Channel conditions are named, versioned grid points (noise type × SNR × codec).

### 6.4 Agent adapters (`FR-A`)
- **FR-A1** `PythonAgent` protocol: an in-process callable receiving timed events and emitting
  text/audio events and tool calls.
- **FR-A2** Reference agents: a deterministic rule-based agent (for tests and fault injection) and
  an LLM-backed cascaded agent (Anthropic optional extra) with configurable endpointing.
- **FR-A3** WebSocket audio adapter (M6) to drive Pipecat / LiveKit-style agents over the network.
- **FR-A4** Tools run against the scenario's world through a harness-owned tool registry, so every
  call is recorded.

### 6.5 Metrics (`FR-M`) — all deterministic unless marked
- **FR-M1** Task success via state check (Lecture 03 §1).
- **FR-M2** Tool-call precision/recall, per-slot argument accuracy with typed comparators,
  forbidden-call rule.
- **FR-M3** WER (Levenshtein, with alignment output) under a versioned normaliser.
- **FR-M4** Entity error rate with typed parsers (date, time, number, money, name, ID).
- **FR-M5** Timeline metrics: voice-to-voice latency p50/p90/p95, cut-in rate, overlap ms,
  barge-in stop latency, barge-in miss rate, dead-air rate.
- **FR-M6** pass^k per scenario and suite.
- **FR-M7** Failure attribution: ASR-caused / LLM-caused / flow-caused / simulator-invalid.
- **FR-M8** *(Advisory, optional)* rubric judge, with κ against human labels via the calibration
  set. Can't block on its own; marked advisory automatically if κ < threshold.

### 6.6 Comparison and gate (`FR-G`)
- **FR-G1** `voxgate compare base cand`: per-metric delta, 95% cluster-bootstrap CI, scenario-level
  sign-flip permutation p-value, MDE given suite size.
- **FR-G2** A gate config (YAML) declares per-metric thresholds and direction, e.g. task success
  must not drop significantly; p95 v2v must not rise > 150 ms significantly; cut-in rate must not
  rise significantly.
- **FR-G3** Exit code 0/1 for CI, plus a markdown summary suitable for a PR comment.
- **FR-G4** Robustness report: success and EER by channel condition (curve + CI).

### 6.7 Validation (`FR-V`)
- **FR-V1** `voxgate validate`: runs the fault-injection study (Lecture 03 §7) offline and writes
  `validation_results.json` with per-fault detection rate and null false-alarm rate.
- **FR-V2** Also validates the metric code itself: WER against hand-computed cases, the SNR mixer
  hits target ± 0.1 dB, the pass^k estimator is unbiased in simulation.
- **FR-V3** **Baseline comparison.** Run the same fault-injection study through two baselines and
  report all three side by side in `validation_results.json`:
  - (a) **LLM-as-judge on the transcript**: a rubric judge scores each call 1–5, and the gate fires
    on a significant drop in mean score;
  - (b) **naive gate**: the same metrics, but a plain mean-difference threshold with no
    statistics.

  The comparison covers detection per fault, false-alarm rate, cost per suite run and wall-clock
  time. It is what turns "it works" into "it works better than the common practice". The judge
  baseline needs an API key and runs on demand, not in CI.
- **FR-V4** **Real-agent study (M5).** Run the example suite against a real cascaded agent (local
  faster-whisper ASR + an LLM) across the SNR grid. Report task success by condition, and the share
  of failures attributed to ASR vs LLM vs flow. This is the project's first *finding*, as opposed
  to a property of the tool.

### 6.8 CLI and outputs (`FR-O`)
- `voxgate run`, `compare`, `gate`, `validate`, `report`, `label` (human labelling for
  calibration), `inspect <trial>` (timeline + alignment view in the terminal).
- Static HTML report (single file) with per-trial timeline, WER alignment and attribution.

## 7. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | Full test suite offline in < 30 s; `voxgate validate` in simulated mode in < 2 min on a laptop |
| NFR-2 | Determinism: the same suite + agent + seed gives byte-identical metrics in text/simulated mode |
| NFR-3 | Python ≥ 3.11; core deps limited to pydantic, numpy, duckdb, pyyaml, typer, rich. Audio and LLM deps are optional extras (`voxgate[audio]`, `voxgate[anthropic]`) |
| NFR-4 | Storage: DuckDB file per project; audio content-addressed on disk |
| NFR-5 | Clean type checking (pyright basic), ruff, ≥ 85% line coverage on `metrics/` and `stats/` |
| NFR-6 | No secrets or PII in the repo; example domain uses synthetic data only |

## 8. Architecture (summary)

```
scenarios.yaml ─┐
conditions.yaml ┼─► Suite (hashed) ─► Runner ──► for each (scenario × condition × trial):
gate.yaml ──────┘                                  Caller ⇄ Channel ⇄ Agent(adapter)
                                                        │        │        │
                                                        └── Clock / EventLog / ToolRegistry(World)
                                                                    │
                                                                    ▼
                                                     Metrics (exact) → Attribution → DuckDB
                                                                    │
                                     compare/gate ◄── Stats (cluster bootstrap, permutation, pass^k)
                                                                    │
                                                              report.html / PR summary / exit code
```

Package layout:

```
src/voxgate/
  models.py        # pydantic: Scenario, Condition, Trial, Turn, Event, ToolCall, Score…
  suite.py         # loading, hashing, version lock
  world.py         # in-memory world + tool registry
  caller/          # scripted.py, llm_persona.py, sanity.py
  channel/         # text.py, simulated.py (corruption + timing), audio.py (tts, mix, codec, asr)
  agents/          # base.py (protocol), rule_based.py, cascaded_llm.py, websocket.py
  metrics/         # wer.py, normalize.py, entities.py, task.py, tools.py, timeline.py, passk.py, attribution.py
  stats/           # cluster_bootstrap.py, permutation.py, mde.py (wraps/ports evalgate.stats)
  judges/          # rubric.py (advisory), calibration.py
  faults/          # fault definitions for validation
  storage.py, runner.py, gate.py, report.py, cli.py
```

**evalgate reuse decision (open question Q1):** evalgate isn't on PyPI yet. Options: (a) publish
evalgate first and depend on it; (b) port `stats.py` + `calibration.py` into voxgate with
attribution. Recommendation: **(b) for v0.x**, which keeps installation to one package, then
revisit.

## 9. Milestones

| M | Scope | Exit criteria | Lecture |
|---|---|---|---|
| **M0** | Repo, packaging, CI, docs (this PRD, ERD, Lectures 01–03) | `pytest` green on empty suite; CI runs | 01–03 |
| **M1** | Models, suite loading/hashing, world + tools, scripted caller, rule-based agent, text mode, task + tool metrics, DuckDB | `voxgate run` on 10 example scenarios; deterministic | 04: state-based evaluation |
| **M2** | Simulated channel (corruption + timing), WER, normaliser, entities, timeline metrics, attribution | Metric unit tests against hand-computed cases | 05: timing models and queues |
| **M3** | Stats: cluster bootstrap, permutation, pass^k, MDE; compare + gate + markdown summary | Gate blocks a hand-made regression | 06: clustered inference |
| **M4** | Fault injection + `voxgate validate` + README numbers | **Headline metric produced** | 07: validating an instrument |
| **M5** | Audio mode: Piper TTS, SNR mixer, codec, faster-whisper; robustness curve; LLM cascaded agent | Robustness curve over 5 SNRs on 30 scenarios | 08: audio signal basics |
| **M6** | LLM persona caller + sanity checks, advisory judge + calibration, WebSocket adapter, HTML report | κ reported on ≥ 50 labelled calls | 09: user simulators and their failure modes |
| **M7** | Publish: GitHub (personal account), PyPI, GitHub Action example, demo GIF, blog post | Public repo + `pip install voxgate` works | — |

M0–M4 is the minimum publishable version. It already earns the resume line.

## 10. Success metrics

| Metric | Target | Measured by |
|---|---|---|
| **Fault detection rate** (headline) | ≥ 6/7 faults detected at ≥ 80% power, suite of ≤ 60 scenarios × 5 trials | `voxgate validate` |
| **Null false-alarm rate** | ≤ 5% (+ simulation slack) over ≥ 200 null comparisons | `voxgate validate` |
| CI coverage of bootstrap intervals | 95% ± 2pp | `voxgate validate` |
| Metric correctness | 100% pass on hand-computed WER / SNR / pass^k cases | unit tests |
| **Detection vs LLM-judge baseline** | voxgate ≥ 6/7; transcript judge expected ≤ 3/7 (it can't see timing) | `voxgate validate --baselines` |
| **False alarms vs naive gate** | voxgate ≤ 5%; naive threshold gate expected 15–30% | `voxgate validate --baselines` |
| Cost / time per suite run | voxgate USD 0 and < 2 min offline; judge baseline's token cost and time reported | `voxgate validate --baselines` |
| Failure attribution coverage | ≥ 90% of failed trials assigned a layer automatically | M5 real-agent study |
| EER vs task-failure correlation | reported (a finding, not a target) | analysis notebook |
| Reproducibility | a reviewer gets identical validation numbers from a fresh clone | README instructions |
| Adoption (post-publish) | stars/issues are nice to have, not a goal | — |

## 11. Risks

| Risk | Mitigation |
|---|---|
| The simulated channel doesn't match real ASR error patterns, so conclusions don't transfer | Calibrate corruption-model parameters against real faster-whisper output on the audio mode; report the gap |
| LLM caller drifts off-script and creates false failures | Scripted callers gate; LLM callers are exploratory, sanity-checked, and invalid trials are excluded and counted |
| Timing in in-process mode isn't real wall-clock | Simulated clock with declared latency models; audio/WebSocket mode uses wall clock. The report states which |
| Scope creep (frameworks, dashboards) | Non-goals list; M0–M4 is the publishable cut |
| Audio deps hard to install (ffmpeg, onnx) | Kept in an optional extra; core works without them |
| Name collision | Check PyPI/GitHub before M0 closes |

## 12. Open questions

- **Q1** Port evalgate stats vs depend on it? (Recommendation above: port.)
- **Q2** Project name: keep `voxgate`?
- **Q3** Build mode: do you write the code with me reviewing and teaching, or do I write it with a
  lecture per milestone explaining it?
- **Q4** GitHub account: the personal (non-`simranb21`) account, same as evalgate. It needs
  `gh auth login` on your side before M7.
- **Q5** Publish evalgate first (it's finished and unpushed)? Two linked repos make a stronger
  portfolio than one.
