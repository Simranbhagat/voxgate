# voxgate

**Measured, not judged: a CI gate for voice agents.**

voxgate calls your voice agent with scripted callers who hesitate, interrupt and get misheard,
then measures the call against ground truth it owns: what the caller actually said, what the
database should look like afterwards, and when every event happened. It blocks a pull request
only when a regression is statistically significant, and it tells you which layer broke.

```bash
python3 -m venv .venv && source .venv/bin/activate     # macOS has no global `pip`
pip install "voxgate[ws] @ git+https://github.com/Simranbhagat/voxgate"   # or: pip install -e ".[dev]"
voxgate validate                              # prove the gate works: fault injection, ~1 min, $0
voxgate run --agent ws://localhost:8765       # your agent, over the voxgate.v1 protocol
voxgate run --agent ollama:qwen2.5:7b         # a local LLM agent (free, offline)
voxgate compare --base-agent ws://main:9001 --cand-agent ws://pr:9002 --gate gate.example.yaml
voxgate inspect reservations.book.03 --trial 1  # replay one call: said vs heard, timing
voxgate robustness --snr clean --snr 5 --snr 0  # real TTS + noise + phone codec + Whisper
```

**Testing your own agent:** see the [user guide](docs/guide.md). Your agent is a black box: it
gets what its ASR heard, says something back, and changes the world only through tools that
voxgate executes and records. Connect it over WebSocket (any language), as a Python factory, or
use the built-in Ollama, Claude or rule-based reference agents. Domains are configuration: a
generic slot-filling engine with typed entities (names, dates, times, counts) ships with a
neutral **restaurant-reservations** reference domain.

## Does the gate work? Fault-injection results

`voxgate validate` plants known regressions in the reference agent and counts how often each
gate blocks them (power), and how often it blocks a PR that changed nothing (false alarms).
Every gate sees the **same runs**; only the decision rule differs. Suite: 60 restaurant-
reservation scenarios × 5 trials, 50 replications per fault, 200 no-change comparisons. CI
re-runs this and checks the numbers in [`validation_results.json`](validation_results.json).

| planted fault | voxgate | naive threshold | i.i.d. t-test | text-only eval |
|---|---|---|---|---|
| +400 ms LLM latency | 100% | 100% | 100% | 4% |
| endpointing 300 → 120 ms | 100% | 100% | 100% | 2% |
| barge-in handling disabled | 100% | 100% | 100% | 2% |
| ASR entity errors 5% → 15% | 100% | 100% | 100% | 6% |
| read-back confirmation dropped | 10% | 78% | 8% | 0% |
| change done as cancel + book | 100% | 100% | 100% | 100% |
| **no change (false-alarm rate)** | **2.5%** | **13.5%** | **0.0%** | **3.0%** |
| **faults caught at ≥ 80% power** | **5/6** | 5/6 | 5/6 | 1/6 |

Smaller versions of the same regressions, where the statistics rather than the metrics decide:

| subtle fault | voxgate | naive threshold | i.i.d. t-test | text-only eval |
|---|---|---|---|---|
| +200 ms LLM latency | 92% | 100% | 90% | 2% |
| endpointing 300 → 260 ms | 100% | 98% | 88% | 4% |
| ASR entity errors 5% → 7% | 98% | 94% | 48% | 4% |

- **A text-only eval is blind to voice.** It catches 1 of 6 regressions, the one that corrupts
  the database. Latency, endpointing, barge-in and ASR regressions never reach a transcript.
- **A naive threshold gate cries wolf.** It blocks 13.5% of PRs that changed nothing; voxgate
  blocks 2.5%, with Holm correction across seven metrics.
- **Pairing buys power.** Baseline and candidate face the same callers and ASR draws, so noise
  cancels: a 5% → 7% ASR regression is caught 98% of the time, vs 48% for the i.i.d. test.
- **One honest miss.** Dropping the read-back costs ~2pp task success here, below the suite's
  minimum detectable effect (~6pp at 60 × 5). voxgate reports that it can't see it.

## On a real LLM agent

The simulated study uses voxgate's own rule-based agent. `voxgate llm-study` repeats it on a
real LLM: **Qwen 2.5 7B running locally on Ollama**, 30 scenarios, one replication per fault,
wall-clock latency ([`llm_agent_results.json`](llm_agent_results.json)).

| comparison | voxgate | naive threshold |
|---|---|---|
| no change (run 1) | pass | **false alarm** |
| no change (run 2) | pass | **false alarm** |
| barge-in disabled | **block** (barge-in miss 0% → 100%) | block |
| ASR entity errors 5% → 15% | **block** (entity errors +6.4pp) | block |
| endpointing 300 → 120 ms | **block** (truncation 11% → 31%, p = 0.0002) | block |
| +400 ms latency | pass: MDE ≈ 1.1 s | block |
| prompt drops the read-back step | pass: MDE ≈ 35pp | pass |

- **No false alarms on a real, nondeterministic agent**, where the naive gate blocked both
  no-change runs.
- **The misses are explained by voxgate's own output, not hidden.** The local model's latency
  varies by seconds under GPU contention, so the minimum detectable latency shift was ~1.1 s;
  Qwen 7B completes only 23% of calls, so task-success changes under ~35pp are invisible at
  n = 30. A faster hosted model and more scenarios would close both.
- **The real agent exposed a metric gap, now fixed.** A slow LLM never starts talking before
  the caller finishes, so *cut-in rate* stayed at 0 even with aggressive endpointing. The real
  harm is truncation: the caller's sentence cut off at a hesitation. voxgate now measures
  `truncation_rate`, which caught the fault on Qwen and sharpened the simulated study
  (300 → 260 ms: 84% → 100%).
- The scripted caller misread 6.5% of Qwen's free-form turns; when confused it restates its
  request, as a real caller would.

## Real audio: robustness across noise

`voxgate robustness` runs the reference agent over a **real** audio channel: each caller line is
synthesised (five English accents), mixed with pink noise at an exact SNR, passed through an
8 kHz μ-law phone codec, and transcribed by **Whisper base.en**. Recognition errors are real,
aligned word by word to what the caller said. 30 scenarios × 3 calls per noise level; brackets
are 95% intervals ([`robustness_results.json`](robustness_results.json)):

| noise | task success | entity errors | names misheard | dates misheard | failures from ASR |
|---|---|---|---|---|---|
| clean line | 54% [44–64] | 20% [13–27] | 53% [47–59] | 0% [0–6] | 36 of 41 |
| 10 dB SNR | 44% [35–55] | 30% [22–38] | 63% [57–68] | 19% [11–32] | 45 of 50 |
| 5 dB SNR | 28% [20–38] | 45% [36–52] | 70% [65–75] | 36% [23–50] | 60 of 65 |
| 0 dB SNR | 10% [5–18] | 56% [49–62] | 84% [80–87] | 54% [38–70] | 73 of 81 |

**Finding: names, not the LLM, break these calls.** Even on a clean line Whisper mishears half
of all spoken names, because short names have homophones whose spelling it can't know
(Li/Lee, Reid/Read, Gray/Grey), so the customer lookup fails before a date is discussed. Spelled
letters are misheard 12–45% of the time. Dates and times are reliable on a clean line and only
degrade under noise. The fix this points at is not a better LLM: it's fuzzy or phonetic name
matching, a second identity factor, and ASR keyword biasing toward known customer names.

Caveats: synthetic voices (one TTS engine), one ASR model, and fewer date/time samples than name
samples because failing calls stop at the identification step.

## How it measures

| Layer | Metric | How |
|---|---|---|
| Task | success, safety violation | outcome check on the end-of-call world (expected ⊆ end state, forbidden ∩ end state = ∅), bipartite matching so one row can't satisfy two expectations |
| Speech | WER, entity error rate | word alignment of what the caller *said* vs what the agent's ASR *heard* |
| Timing | p95 voice-to-voice, cut-in rate, truncation rate, barge-in miss rate | arithmetic on one event clock; the simulator knows when each utterance truly ends |
| Attribution | asr / timing / llm / flow | did the agent act on a value the ASR invented (from recorded tool args)? did a premature endpoint swallow an entity? |

**Statistics.** Trials of one scenario are correlated, so voxgate averages within scenario,
pairs baseline and candidate by scenario, and runs a one-sided sign-flip permutation test against
a practical margin (e.g. p95 may rise up to 150 ms), with a cluster-bootstrap CI and the minimum
detectable effect. Holm–Bonferroni holds the family-wise false-alarm rate at 5%.

**Seeding.** Callers and channel are seeded by the suite: baseline and candidate face the same
hesitations and ASR draws, monotone-coupled so a higher error rate adds errors on top. The
agent's own randomness is seeded by the run, so a no-change comparison is two genuinely
different runs.

## Architecture

```
scenario.yaml ─► Caller (scripted, domain) ─► Voice channel ─────────────► Agent (black box)
                     ▲   text | simulated ASR+timing | real TTS→noise→codec→Whisper   │
                     └──────── classifier: which question did the agent ask? ◄─────────┤
                                                                                       │ tool calls
                     World ◄──── ToolBox (harness-owned, every call recorded) ◄─────────┘
                       │
                       ▼
        exact metrics + attribution ─► DuckDB run store ─► compare / gate ─► exit code, PR summary
```

Agents connect as: in-process Python (`Agent` protocol), WebSocket (`voxgate.v1`), Ollama,
Claude, or the rule-based reference agent. Domains (tools, caller, entity vocabulary) plug in via `voxgate.domain`.

## Limits

- The scripted caller recognises the agent's questions with keyword rules: it misread 6.5% of a
  7B LLM's turns. Those show up as `unknown` acts in `voxgate inspect`; an LLM-driven caller
  is the planned fix.
- TTS in audio mode uses macOS `say`; other platforms need a TTS backend added.
- The simulated channel's error and latency parameters are set by hand. Use audio mode or your
  own call data to calibrate them before quoting absolute numbers.
- One reference domain ships (reservations); others are a short `SlotDomain` config (see the
  guide), or a custom `Domain` implementation for calls that don't fit the slot shape.
- The LLM-as-judge baseline (`voxgate validate --judge`) is implemented but its results are not
  published here yet.
