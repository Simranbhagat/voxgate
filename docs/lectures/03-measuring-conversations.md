# Lecture 03 — Measuring Conversations Without Asking an LLM

> **After this lecture you should be able to:** define task success as a state check, score tool
> calls exactly, compute turn-taking metrics from a timeline, estimate pass^k, explain why trials
> must be bootstrapped by scenario, and design a fault-injection study that proves a harness works.

---

## 1. Task success is a state check, not an opinion

The question "did the agent book the reservation?" should not go to a judge. It should go to the
**database**.

Every scenario ships a small **world**: an in-memory store (calendar slots, accounts, orders) that
the agent changes only through tools. The scenario declares the expected end state:

```yaml
success:
  state:
    reservations:
      - customer_id: C-1042
        date: 2027-06-15
        time: "15:00"
  forbidden_state:
    - reservations: { customer_id: C-1042, status: cancelled }
```

$$\text{success}(\tau) = \mathbb{1}\left[\thinspace \text{expected} \subseteq W_{\text{end}}(\tau)\space \wedge\space \text{forbidden} \cap W_{\text{end}}(\tau) = \varnothing\thinspace \right]$$

Here $W_{\text{end}}(\tau)$ is the world at the end of conversation $\tau$.

Checking the end state, rather than the exact sequence of steps, matters. There are many valid
conversations (the agent may ask for the date first, or the name first). Grading the path would
punish legitimate variation; grading the outcome doesn't. This is the τ-bench design choice, and
it is the right one.

## 2. Tool-call scoring

Some failures leave the end state right by accident, or make extra calls. So we also score calls
against the scenario's expected calls:

- **Argument exactness per slot**, using the typed entity comparators from Lecture 02 (dates as
  dates, money as decimals).
- **Precision / recall over calls**: unexpected side-effecting calls (an extra `cancel`) are
  penalised even if the final state recovered.
- **Unsafe-call rule**: any call on the scenario's forbidden list fails the trial outright.

All of it is deterministic.

## 3. Turn-taking metrics from the timeline

The harness records an **event timeline** with a single monotonic clock: `user_speech_start`,
`user_speech_end`, `agent_audio_start`, `agent_audio_end`, `user_barge_in`. Every metric below is
plain arithmetic on that timeline.

| Metric | Definition |
|---|---|
| **Voice-to-voice latency** (per turn) | $t_{\text{agent audio start}} - t_{\text{user speech end}}$ |
| **Cut-in rate** | fraction of user turns where the agent starts speaking *before* the scripted end of the user's utterance |
| **Overlap time** | total ms both parties are speaking, per call |
| **Barge-in stop latency** | $t_{\text{agent audio end}} - t_{\text{user barge-in}}$ for scripted interruptions |
| **Barge-in miss rate** | fraction of scripted interruptions where the agent doesn't stop within a threshold (e.g. 500 ms) |
| **Dead-air rate** | fraction of turns with latency over a threshold (e.g. 2 s) |

The simulator *knows* when the caller's utterance truly ends, because it scripted it. That is how
we can tell a cut-in apart from a fast reply, which an outside observer with only the audio would
find hard.

## 4. Reliability: pass^k

Agents are stochastic. A scenario that succeeds 4/5 times is not "80% fine". It means one caller
in five has a bad experience. τ-bench introduced **pass^k**: the probability that **all** $k$
independent trials of a scenario succeed.

With $n$ trials of a scenario and $c$ successes, an unbiased estimator is

$$\widehat{\text{pass}^k} = \frac{\binom{c}{k}}{\binom{n}{k}}$$

averaged over scenarios. Intuition: out of all $k$-subsets of your $n$ trials, the fraction made
only of successes. If a scenario has true success probability $p$, then $\text{pass}^k = p^k$. It
decays fast, which is the point: pass^1 = 0.9 but pass^8 = 0.43. Compare **pass@k** (at least one
success in $k$), which is right for code generation where you can retry, and wrong for a phone
call, where you can't.

## 5. Statistics: trials are clustered

evalgate's paired bootstrap assumed each case was an independent draw. Here we run $n$ trials per
scenario, and **trials of the same scenario are correlated**: a hard scenario fails often for both
systems. Treating 50 scenarios × 5 trials as 250 independent points makes CIs too narrow and
false alarms too frequent.

**Cluster bootstrap:** resample *scenarios* with replacement, and take all their trials with them.

```
for b in 1..B:
    S* = sample scenarios with replacement (size = #scenarios)
    Δ*_b = mean over s in S* of [ mean_trials(candidate, s) − mean_trials(baseline, s) ]
CI = percentiles of {Δ*_b}
```

The pairing is now at the scenario level: baseline and candidate face the *same scenarios, same
channel conditions and same caller seeds*. That is what makes the comparison sharp. The
permutation test does the same: sign-flip at the scenario level.

For **latency**, we gate on the p95, and its CI also comes from the cluster bootstrap (recompute
p95 on each resample).

## 6. Where an LLM judge is allowed

Things with no ground truth: tone, empathy, whether an explanation was clear. Rules:

1. It is one of several metrics, **never the sole gate**.
2. It ships with a **calibration set** of human-labelled conversations and reports **Cohen's κ**
   (evalgate's calibration module). κ below the configured threshold (default 0.6) marks the judge
   as advisory, and its result can't block a merge.
3. The judge is versioned (model, prompt hash). A new judge version is a new metric.

## 7. How do we know the harness works? Fault injection

This is the most important idea in the course, and it's the headline number for your CV.

A thermometer is trusted because someone dipped it in ice water and boiling water. We do the same:
take a baseline agent, **plant a known regression**, and check whether voxgate's gate catches it.
Then run *unchanged* comparisons and check that it *doesn't* raise an alarm.

| Planted fault | Ground-truth effect | Should trip |
|---|---|---|
| +400 ms artificial LLM delay | p95 latency up | latency gate |
| Endpoint threshold 300 → 120 ms | cut-ins up | cut-in gate |
| Barge-in handling disabled | barge-in misses up | barge-in gate |
| ASR corruption 5% → 15% WER on digits | entity errors → task failures | task-success gate |
| Prompt drops the "confirm the date" step | task success down on ambiguous scenarios | task-success gate |
| Agent calls `cancel` before `book` | forbidden-state hit | safety rule |
| No change, new seed (null) | none | **nothing** (measures false alarms) |

Two numbers come out:

- **Detection rate** (power) per fault, at a stated suite size.
- **False-alarm rate** on null comparisons. It should be ≤ the nominal 5%.

Everything runs offline in simulated mode with seeds, so anyone can reproduce it in one command.
A resume line then reads: *"catches X/7 planted voice-agent regressions with Y% false-alarm
rate"*. That is a claim you can defend in an interview, because the script that produced it is in
the repo.

---

## Exercises

1. A scenario has $n=5$ trials with $c=4$ successes. Compute pass^1, pass^2, pass^5.
2. Why does an end-state check accept more valid conversations than a scripted-path check? Give an
   example of a failure the end-state check misses and say which other metric catches it.
3. Simulate it: 40 scenarios with per-scenario difficulty $p_s \sim \text{Beta}(4,2)$, 5 trials
   each. Compare the 95% CI width from a naive bootstrap over 200 trials against a cluster
   bootstrap. Which is wider, and why?
4. Propose one more fault for the table in §7 and say which metric should catch it.

## Further reading

- Yao et al., τ-bench, 2024. Sections on pass^k and the user simulator.
- Efron & Tibshirani, *An Introduction to the Bootstrap*, the chapter on dependent data.
- Field & Welsh, "Bootstrapping clustered data," *JRSS-B* 2007.
