# Lecture 01 — Anatomy of a Voice Agent, and Why It Is Hard to Evaluate

> **Course:** Building voxgate, a voice-agent evaluation harness
> **Prerequisites:** evalgate (Phase 08): paired comparisons, bootstrap CIs, Cohen's κ
> **After this lecture you should be able to:** draw the pipeline of a voice agent, name where each
> failure mode comes from, write down a latency budget, and explain why a text-only eval misses
> most voice failures.

---

## 1. What a voice agent is

A **voice agent** is an LLM agent whose input and output are speech, usually in real time. Think of
a phone line that takes restaurant reservations, a support bot, or an in-car assistant. Two designs are common.

### 1.1 The cascaded pipeline (most production systems today)

```
caller audio ──► VAD ──► STT (ASR) ──► LLM (+ tools) ──► TTS ──► agent audio
                  │                                                 ▲
                  └──── turn-taking / endpointing controller ───────┘
```

| Stage | Job | What can go wrong |
|---|---|---|
| **VAD** (voice activity detection) | Decide, frame by frame (often every 10–30 ms), whether someone is speaking | Background noise counted as speech; quiet speech missed |
| **Endpointing** | Decide the user's turn is *finished* | Too eager: cuts the caller off mid-sentence. Too patient: long silences ("dead air") |
| **STT / ASR** (speech-to-text, automatic speech recognition) | Turn audio into words | Wrong words, especially names, numbers and dates, accents, and noisy or 8 kHz phone audio |
| **LLM** | Decide what to say and which tools to call | The usual LLM failures, *plus* acting on a wrong transcript |
| **TTS** (text-to-speech) | Turn the reply into audio | Mispronounced names, robotic delivery, slow time-to-first-byte |
| **Barge-in handling** | Stop talking when the caller interrupts | Talks over the caller; or stops for a cough |

### 1.2 Speech-to-speech ("realtime") models

One model takes audio in and produces audio out, so there is no separate text step inside. Latency
can be lower and tone can carry through. The catch for us is that **there is no ground-truth
transcript inside the system to inspect**. We evaluate it from the outside: what audio went in,
what audio came out, and when.

**Design consequence for voxgate:** treat the agent as a black box that speaks a timed stream of
audio (or text) events. Then one harness evaluates both designs.

---

## 2. The central idea: errors compound across stages

Suppose each stage succeeds independently with some probability. Getting a booking right needs the
caller's date heard correctly (ASR), understood (LLM), and confirmed (TTS plus the caller agreeing).
With per-turn success probability $p$ and a task that needs $m$ critical turns:

$$P(\text{task succeeds}) \approx p^{m}$$

With $p = 0.97$ and $m = 8$, $0.97^8 \approx 0.78$. A system that looks 97% good turn by turn fails
about one call in five. This is why we score **whole conversations (tasks)**, not single replies.
evalgate scored one input → one output. voxgate scores a **multi-turn trajectory**.

The independence assumption is optimistic. In practice errors are *correlated*: one misheard
account number gets repeated, confirmed and acted on. A misheard word in turn 2 can poison turn 7.
The point of a simulation harness is to measure this end to end rather than multiply guesses.

---

## 3. Latency is a correctness property in voice

In a chat UI, 3 seconds is fine. On a phone call, 3 seconds of silence makes the caller say
"hello?", which the agent then hears as a new turn. Everything goes wrong from there.

### 3.1 The human baseline

Across many languages, the typical gap between one speaker stopping and the next starting is
around **200 ms** (Stivers et al., *PNAS* 2009, a 10-language study). Humans start planning a reply
*before* the other person finishes. A pipeline that waits for the end of speech, then transcribes,
then thinks, then speaks, is structurally behind.

### 3.2 The latency budget

Define **voice-to-voice latency** for a turn as

$$L_{v2v} = t_{\text{agent first audio}} - t_{\text{user speech end}}$$

It decomposes roughly as:

$$L_{v2v} \approx L_{\text{endpoint}} + L_{\text{STT}} + L_{\text{TTFT}} + L_{\text{TTS}} + L_{\text{network}}$$

In order: the silence the endpointer waits before deciding you've finished, speech-to-text
finalisation, the LLM's time to first token, the TTS time to first byte, and network/telephony.

A worked example (illustrative numbers, not benchmarks):

| Component | ms |
|---|---|
| Endpoint silence threshold | 300 |
| STT finalisation | 100 |
| LLM time-to-first-token | 350 |
| TTS time-to-first-byte | 150 |
| Network / telephony | 100 |
| **Total** | **1000** |

Notice the biggest lever is often the **endpoint threshold**, a single config number. Lower it to
150 ms and you save 150 ms on every turn, but you cut people off more often. That is a
**trade-off curve**, and it is exactly what an eval harness should measure, not guess.

### 3.3 Why we report percentiles, not means

Latency distributions are right-skewed (long tail). A mean of 800 ms can hide that 1 turn in 20
takes 3 s. The caller remembers the 3 s. So voxgate reports **p50, p90 and p95**, and gates on
p95. Recall from evalgate that a percentile from a small sample is noisy. We will bootstrap its CI
the same way we bootstrapped the mean.

---

## 4. A taxonomy of voice-agent failures

Every metric in voxgate exists to catch one of these. Learn the table: it is the spine of the PRD.

| # | Failure | Layer | Example | Metric that catches it |
|---|---|---|---|---|
| F1 | **Mishearing** | ASR | "fifteenth" → "fiftieth" | WER, entity error rate |
| F2 | **Acting on a mishearing** | LLM | Books the 50th… which doesn't exist; or the wrong day | Task success, tool-call accuracy |
| F3 | **Cut-off** | Endpointing | Agent replies while caller is mid-sentence | Cut-in rate |
| F4 | **Dead air** | Latency | 2.5 s of silence | p95 voice-to-voice latency |
| F5 | **Talking over** | Barge-in | Caller says "no, wait" and agent keeps going | Barge-in stop latency, overlap time |
| F6 | **Hallucination / policy breach** | LLM | Promises a refund it can't give | Rubric judge, deterministic policy checks |
| F7 | **Not robust** | Whole stack | Fine in quiet, collapses at 10 dB SNR or on 8 kHz phone audio | Success-vs-condition curve |
| F8 | **Flaky** | Whole stack | Succeeds 4 times in 5 on the same scenario | pass^k (Lecture 03) |

Text-only evals see **F2 and F6** at best. Six of the eight failures are invisible unless you
simulate the audio channel and the clock. That sentence is voxgate's reason to exist.

---

## 5. How you evaluate a conversation: simulation

You can't ship a human to call your agent 2,000 times per pull request. So you build a **simulated
caller**:

1. A **scenario** says who is calling and what they want: persona, goal, facts they know
   (party size, preferred time), and what "success" means (for example, a `book_table`
   tool call with these arguments).
2. A **user simulator** (a scripted policy or an LLM playing the persona) produces the caller's
   turns.
3. A **channel** sits between them. It turns caller text into audio (TTS), degrades it (noise,
   phone codec), and lets the agent's ASR hear it. In the cheap offline mode, a statistical model
   corrupts the text to a target word error rate (WER) instead.
4. A **clock** records when everything happened, so latency and overlap are measurable.
5. **Judges** score the finished conversation: deterministic checks first, an LLM rubric only where
   needed.

This is the same pattern as τ-bench (Yao et al., 2024), which evaluates tool-using agents with an
LLM user simulator and a database-state check. voxgate adds the **audio channel and the clock**.

> **Important caveat (keep it in mind all course):** a simulator is a *model* of a caller, and a
> wrong model gives confident, wrong evals. Lecture 03 covers how we check the simulator: realism
> checks, and keeping scripted callers for anything that must be deterministic.

---

## 6. What evalgate gives us, and what's new

| Already have (evalgate) | New in voxgate |
|---|---|
| Version-locked golden sets | Version-locked **scenarios + channel conditions** |
| Single-turn providers | **Multi-turn conversation loop** with a user simulator |
| Deterministic + rubric judges | Trajectory judges, tool-call checks, **WER**, **timing metrics** |
| Paired bootstrap, permutation test | **Cluster bootstrap** (trials are nested in scenarios) and **pass^k** |
| Cohen's κ judge calibration | Same, applied to conversation-level labels |
| CI gate on quality / cost / p95 | Gate on **task success, p95 voice-to-voice latency, cut-in rate** |
| `validate_harness.py` | **Fault injection**: plant known voice regressions and measure whether the gate catches them. This is the headline metric for your CV. |

---

## Key terms

- **VAD**: voice activity detection, a per-frame speech / no-speech decision.
- **Endpointing**: deciding a speaker's turn has ended.
- **ASR / STT**: automatic speech recognition, also called speech-to-text.
- **TTFT / TTFB**: time to first token (LLM) / time to first byte (TTS).
- **Voice-to-voice latency**: from the end of user speech to the agent's first audio.
- **Barge-in**: the user interrupting while the agent is talking.
- **SNR**: signal-to-noise ratio, in dB (Lecture 02).
- **Trajectory**: the full sequence of turns, tool calls and timings in one conversation.

## Exercises

1. A pipeline has endpoint 400 ms, STT 120 ms, TTFT 500 ms, TTS 200 ms, network 80 ms. What is
   $L_{v2v}$? Which single change gives the biggest saving, and what failure does it risk?
2. Per-turn correctness is 0.95. How many critical turns can a task have before success falls
   below 70%? Why is the true number probably worse?
3. For each failure F1–F8, say whether a text-only eval (typed caller, typed agent) could detect
   it. Justify each in one line.
4. Why gate on p95 latency rather than mean? Give a distribution where the means are equal but the
   p95 values differ by 2×.

## Further reading

- Stivers et al., "Universals and cultural variation in turn-taking in conversation," *PNAS* 2009.
- Yao et al., "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains," 2024.
- Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), 2022.
  Read section 4 on text normalisation before Lecture 02.
- Pipecat and LiveKit Agents docs, both open-source voice-agent frameworks. Skim their pipeline
  diagrams and compare them to §1.1.
