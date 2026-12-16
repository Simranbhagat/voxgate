# voxgate user guide

voxgate answers one question per pull request: *did this change make the voice agent worse,
in which layer, and is the difference real or noise?* This guide covers testing your own agent,
writing scenarios, configuring the gate, running in CI, and real-audio mode.

## 1. Concepts in one paragraph

A **scenario** is a caller with a goal (book, cancel, ...), the facts they know, how they speak,
and a small **world** (database tables) plus the end state that counts as success. voxgate's
**scripted caller** talks to your **agent** through a **voice channel**: text, simulated (an ASR
confusion model plus a timing model) or real audio (TTS → noise → phone codec → Whisper). Every
event lands on one clock. Afterwards voxgate scores the call exactly: task success from the
world's end state, entity errors from what was said vs heard, latency and cut-ins from the
clock. `compare` runs two versions over the same callers and blocks only on significant
regressions.

## 2. Testing your own agent

voxgate treats your agent as a black box. Pick one way to connect it:

| Spec | When |
|---|---|
| `--agent ws://host:port` | your agent runs as a service (any language) |
| `--agent mypkg.module:factory` | your agent is a Python object in the same environment |
| `--agent claude[:model]` | the reference LLM agent (needs `voxgate[judge]` and credentials) |
| `--agent rule` | the built-in reference agent (default; used for fault injection) |

### The voxgate.v1 WebSocket protocol

Text frames, one JSON object each. voxgate is the client.

```text
voxgate → agent   {"type": "start", "protocol": "voxgate.v1", "call_id": "...", "tools": [...]}
voxgate → agent   {"type": "user", "text": "what the ASR heard"}
agent  → voxgate  {"type": "tool_call", "id": "1", "name": "book_table", "args": {...}}
voxgate → agent   {"type": "tool_result", "id": "1", "result": ...}        (or "error": "...")
agent  → voxgate  {"type": "say", "text": "...", "end": false}
```

After `start` and after each `user` message the agent may make any number of tool calls, one at
a time, then sends exactly one `say`. Tools run inside voxgate against the scenario's world, so
every call is recorded and the end state can be checked. Set `"end": true` on the last `say`
(goodbye or transfer). Leave out `think_ms`: voxgate then measures your real response time.

`examples/ws_agent/serve.py` is a runnable reference server, and
`tests/test_external_agents.py` proves an agent behaves identically in-process and over the wire.

### What voxgate simulates around a text agent

Your agent receives text and returns text. voxgate supplies the voice layer around it, configured
with `--set`: endpointing (`endpoint_ms`), barge-in handling (`barge_in`, `barge_stop_ms`), ASR
latency and errors (`asr_ms`, `asr_entity_err`), TTS latency (`tts_ms`). That lets you test
pipeline settings and agent logic separately, or together.

## 3. Writing scenarios

```yaml
id: reservations.book.03
goal: Book a table for 4 for John Li on June 19 at 9pm.
domain: voxgate.domains.reservations   # the module that knows this kind of call
max_turns: 16
caller:
  intent: book
  facts: {first: john, last: li, date: "2027-06-19", time: "21:00", party_size: 4}
  wpm: 160                      # speaking rate
  pause_prob: 0.3               # chance of a mid-sentence hesitation
  barge_in: false               # talk over the agent's read-back
initial_world:
  customers: [{id: C-1003, name: John Li}]
  tables: [{date: "2027-06-19", time: "21:00", seats: 4, free: true}]
  reservations: []
expected_state:                 # rows that must exist at the end (subset match)
  reservations: [{customer_id: C-1003, date: "2027-06-19", time: "21:00", party_size: 4, status: booked}]
forbidden_state: {}             # rows that must NOT exist (e.g. a wrong-day booking)
```

Rules voxgate enforces at load time: expected and forbidden tables must exist in the world, and
a scenario an agent could pass by doing nothing is rejected as vacuous. Quote dates and times
(`"2027-06-19"`, `"21:00"`): unquoted, YAML turns them into a date object and a base-60 integer.

**Hard cases are the point.** Put a free table on the date
or time an ASR error would produce (fifteenth/sixteenth, seven/eleven p m), a party size with a
confusable neighbour (six/sixteen), a second customer one sound away (Maria/Mario Reid), and
callers who hesitate or interrupt. `examples/reservations/generate.py` generates such a suite.

### Your own domain

The harness, metrics and statistics know nothing about any business. Most task-oriented voice
agents share one shape: identify the caller, collect a few typed values, read them back, call a
tool. voxgate ships that shape as a generic engine, so a new domain is configuration:

```python
from voxgate.domains.entities import Count, Date, Time
from voxgate.domains.slots import Intent, Slot, SlotDomain

DOMAIN = SlotDomain(
    name="mycompany.voice.domain",
    intents=[Intent("book", ["book"], "hi i would like to book", ["date", "time"], act=_book)],
    slots=[
        Slot("date", Date(2027, 6), "what date would you like", {"date", "day", "when"}),
        Slot("time", Time(), "and what time", {"time"}, prefix=["at"]),
    ],
    tools={"find_customer": (find_customer, False), "book": (book, True)},
    tool_specs=[...],  # JSON schemas shown to external agents
    agent_brief="...",  # system prompt for the reference LLM agent
    find_person_tool="find_customer",
    person_table="customers",
    person_key="customer_id",
    record_table="bookings",
    record_key="booking_id",
)
```

Typed entities (`PersonName`, `Date`, `Time`, `Count`, `Spelled`) know how they are spoken,
parsed, rendered for TTS and misheard; add your own by subclassing `EntityType`. From the config
voxgate derives the scripted caller, the classifier for the agent's questions, entity scoring,
and a reference rule-based agent. `voxgate/domains/reservations.py` is a complete example; a
domain that doesn't fit the slot shape can implement the `voxgate.domain.Domain` protocol
directly.

## 4. The gate

```bash
voxgate compare --base-agent ws://main:9001 --cand-agent ws://pr:9002 --gate gate.yaml
```

Per metric: scenario-paired deltas, a one-sided sign-flip permutation test against a practical
margin, a cluster-bootstrap 95% CI, and the minimum detectable effect. Holm–Bonferroni keeps the
chance of any false block at `alpha` across all gated metrics. Exit code 0 = pass, 1 = block,
2 = the runs can't be compared (different suite hash or clock kind). See `gate.example.yaml`.

Stored runs: every `run`/`compare` saves to `.voxgate/voxgate.duckdb`. `voxgate runs` lists
them; `voxgate compare --base-run ID --cand-run ID` compares stored runs without re-running, so
CI can compare a PR against the last main-branch run.

**Reading a result.** "pass" with a large MDE means *not enough evidence*, not *no regression*:
add scenarios or trials before trusting it for small effects.

## 5. CI

`docs/ci-example.yml` is a GitHub Actions job that starts both agents, runs `compare`, posts the
markdown summary and fails the PR on a block. Simulated mode needs no network, keys or GPU.

## 6. Real-audio mode

```bash
pip install "voxgate[audio]"         # faster-whisper; TTS is macOS `say`
voxgate robustness --snr clean --snr 10 --snr 5 --snr 0
```

Caller lines are synthesised in one of five English accents, pink noise is mixed at an exact
SNR (tested to ±0.1 dB), the audio goes through 8 kHz μ-law like a phone line, and Whisper
transcribes it. Entity errors are then real recognition errors, aligned word by word to what
the caller said. Audio mode is slow (seconds per call), so use it for robustness studies on a
slice of the suite and simulated mode for per-PR gating.

## 7. Validating the instrument

`voxgate validate` plants known regressions in the reference agent and reports detection and
false-alarm rates for voxgate's gate and three baselines (naive threshold, i.i.d. t-test,
text-only eval). Re-run it after changing the statistics or the simulator: it is the test that
the gate still measures what it claims.
