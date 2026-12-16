# Changelog

## 0.3.0 — 2026-12-16

General by design, neutral by example, tested on a real LLM agent.

- **Generic slot-filling engine** (`voxgate.domains.slots`) with **typed entities** (names,
  dates, times, counts, spelled letters): a new domain is configuration, not code.
- **Neutral reference domain:** restaurant reservations (book / change / cancel).
- The rule-based reference agent is generic over the domain.
- **Ollama agent** (`--agent ollama:qwen2.5:7b`): a free, local LLM agent, seeded per run.
- **`voxgate llm-study`:** gate a real LLM agent against planted faults and no-change reruns.
- **`truncation_rate` metric:** catches premature endpointing even when a slow agent never
  talks over the caller (found by the LLM study).
- Robustness study: choice of Whisper model, several calls per level, 95% intervals on every rate.
- Caller: restates its request when confused, acknowledges statements, checks real names only.

## 0.2.0 — 2026-12-15

Production readiness: voxgate can now test agents it doesn't own.

- **Black-box agents.** An `Agent` protocol (`start` / `respond`) with a recorded `ToolBox` as
  the only door to the world. The reference rule-based agent runs behind it and now infers the
  caller's intent from speech instead of reading the scenario.
- **External agents.** The `voxgate.v1` WebSocket protocol (`--agent ws://…`), Python factories
  (`--agent pkg.mod:factory`), and a Claude reference agent (`--agent claude`). A conformance
  test proves an agent behaves identically in-process and over the wire.
- **Real-audio channel.** TTS in five English accents → pink noise at an exact SNR → 8 kHz
  μ-law → Whisper. `voxgate robustness` produces a robustness curve with failure attribution.
- **Run store.** DuckDB at `.voxgate/voxgate.duckdb`; `voxgate runs`; compare stored runs by id.
- **Suite hashing.** `compare` refuses runs on different suites or with different clock kinds.
- **Gate config** in YAML (`gate.example.yaml`); `--summary` writes the PR-comment markdown.
- **Pluggable domains** (`domain:` in a scenario; `voxgate.domain` interface).
- **Entity errors by word alignment**, so an ASR deletion earlier in a sentence can no longer
  misattribute an entity error.
- Black-box failure attribution from recorded tool arguments.
- CI: format check, 85% coverage gate, and a check that the published validation numbers
  reproduce.

## 0.1.0 — 2026-12-14

Simulated voice channel, rule-based reference agent, exact metrics, scenario-paired statistics
with Holm correction, `compare` / `inspect` / `validate`, and the fault-injection study.
