# Lecture 02 — Measuring Speech: WER, Entity Errors, and the Channel

> **After this lecture you should be able to:** compute word error rate by hand with dynamic
> programming, explain why normalisation can move WER by several points, define an entity error
> rate that predicts task failure better than WER, and mix noise into speech at an exact SNR.

---

## 0. The course principle: measured, not judged

Many "AI eval" projects end up as *ask a second LLM whether the first one did well*. That has three
problems. It is noisy (the judge is a sample from a distribution too). It is biased (judges prefer
long, confident, same-family answers). And it is unfalsifiable when nobody checks the judge.

voxgate takes a different route, and the reason is a property of simulation:

> **In a simulated call we author the caller, so we own the ground truth.** We know the exact words
> the caller spoke, the facts they hold, the outcome that counts as success, and the exact time
> of every event. Most quality questions therefore have an **exact, computable answer**. Nobody
> needs to be asked.

The hierarchy we follow, from most to least trusted:

1. **Exact measurement against known ground truth.** WER against the script; timing from the clock.
2. **Deterministic state checks.** Did the database end in the expected state? Were the right tool
   calls made with the right arguments?
3. **Rule-based checks.** Regex or structured policy rules (the agent must never read a full card
   number back).
4. **Calibrated model judge.** Only for things that are truly subjective (was the agent polite?).
   It must report Cohen's κ against human labels, and it **may not gate on its own**.

This lecture covers level 1 for the audio layer.

---

## 1. Word error rate (WER)

### 1.1 Definition

Align the **reference** $r$ (what was actually said, which we know because we scripted it) with
the **hypothesis** $h$ (what the ASR heard). Count the minimum number of word-level edits:

- $S$ = substitutions, $D$ = deletions, $I$ = insertions; $N$ = number of words in the reference.

$$\text{WER} = \frac{S + D + I}{N}$$

Two facts people get wrong in interviews:

- **WER can exceed 1.0.** If the ASR outputs lots of extra words, insertions are unbounded.
- **WER isn't symmetric**, because $N$ comes from the reference.

### 1.2 Computing it: Levenshtein distance by dynamic programming

Let $D[i][j]$ be the minimum edits to turn the first $i$ reference words into the first $j$
hypothesis words.

$$D[i][0] = i, \qquad D[0][j] = j$$
$$D[i][j] = \min\begin{cases} D[i-1][j] + 1 & \text{(deletion)} \cr  D[i][j-1] + 1 & \text{(insertion)} \cr  D[i-1][j-1] + [\thinspace r_i \ne h_j\thinspace ] & \text{(substitution or match)} \end{cases}$$

WER is $D[N][M]/N$. Time and memory are $O(NM)$. Backtracking through the table recovers *which*
words were substituted, and we need that for §3.

**Worked example.** Reference: `book the fifteenth at three`. Hypothesis: `book a fiftieth at three pm`.

| | | book | a | fiftieth | at | three | pm |
|---|---|---|---|---|---|---|---|
| | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| book | 1 | **0** | 1 | 2 | 3 | 4 | 5 |
| the | 2 | 1 | **1** | 2 | 3 | 4 | 5 |
| fifteenth | 3 | 2 | 2 | **2** | 3 | 4 | 5 |
| at | 4 | 3 | 3 | 3 | **2** | 3 | 4 |
| three | 5 | 4 | 4 | 4 | 3 | **2** | **3** |

Edits = 3 (the→a, fifteenth→fiftieth, +pm). WER = 3/5 = **0.60**. You will implement this in
`voxgate/metrics/wer.py` and test it against this table.

### 1.3 Normalisation: the hidden variable

Is `3:00 PM` vs `three pm` an error? Is `Dr.` vs `doctor`? Without a fixed **text normaliser**
(lowercase, strip punctuation, expand numbers and abbreviations), WER differences between two
systems can be produced entirely by formatting. The Whisper paper (§4) shows normalisation alone
moving WER substantially. Rules for voxgate:

- Normalisation is **versioned and stored with the run.** Change the normaliser and you have a new
  metric, so old and new runs aren't comparable.
- We report WER under the normaliser, and keep the raw strings so anyone can recompute.

---

## 2. Why WER is not enough: entity error rate

WER weights every word equally. In a booking call, `um` → `uh` costs nothing, and `fifteenth` →
`fiftieth` costs the whole task. A system can *improve* WER and *worsen* task success by fixing
filler words while breaking digits.

So each scenario declares its **critical entities**: the slots that must survive the channel
(dates, times, names, account numbers, amounts). Because we authored the scenario, we know their
exact values.

$$\text{EER} = \frac{\char35 \lbrace \text{critical entities not recovered exactly in the ASR output}\rbrace }{\char35 \lbrace \text{critical entities spoken}\rbrace }$$

"Recovered" is checked after the same normalisation, with entity-type parsers (a date parser
compares dates, not strings, so `15th of March` = `March 15`). Hypothesis to test in our own data:
**EER predicts task failure much better than WER does.** We will measure this as a correlation
in a later lecture. Don't assume it.

---

## 3. Attributing failures to a layer

Since we have the reference text, the ASR output, *and* the tool calls, each failed task can be
assigned a cause automatically. No judge is needed:

```
critical entity wrong in ASR output, and wrong in the tool call   → ASR-caused (F1→F2)
critical entity right in ASR output, but wrong in the tool call   → LLM-caused (reasoning)
entity right everywhere, but task still failed                    → policy / flow-caused
```

This **causal attribution** is something LLM-as-judge evals cannot give you reliably. It is also
what an engineer needs: *which component do I fix?*

---

## 4. The channel: making audio realistically bad, on purpose

### 4.1 Signal-to-noise ratio

For a speech signal $s$ and noise $n$ (both arrays of samples), power is the mean square:
$P_s = \frac{1}{T}\sum_t s_t^2$, $P_n = \frac{1}{T}\sum_t n_t^2$.

$$\text{SNR (dB)} = 10 \log_{10}\frac{P_s}{P_n}$$

To mix noise in at a *target* SNR, scale the noise by $\alpha$:

$$\alpha = \sqrt{\frac{P_s}{P_n \cdot 10^{\thinspace \text{SNR}/10}}}, \qquad x = s + \alpha\thinspace  n$$

Check: the new noise power is $\alpha^2 P_n = P_s / 10^{\text{SNR}/10}$, so the ratio is exactly the
target. At 0 dB the noise is as loud as the speech; at 20 dB it is 100× quieter. A useful sweep is
{clean, 20, 10, 5, 0} dB.

### 4.2 Telephony

Phone calls are often 8 kHz with μ-law companding. Speech above ~4 kHz (much of what tells "s"
from "f") is gone, so "fifteen" vs "fifty" gets harder. voxgate's channel conditions are a
**declared, versioned set** (noise type × SNR × codec × optional packet loss), the same way
evalgate version-locked golden sets.

### 4.3 Two channel modes

| Mode | How | Cost | Use |
|---|---|---|---|
| **Simulated** | A statistical corruption model applies substitutions/deletions/insertions to text at a target WER, with a higher error rate on entity tokens | Free, offline, deterministic given a seed | Unit tests, CI on every PR, the harness's own validation |
| **Real audio** | TTS (e.g. Piper, local) → mix noise at SNR → codec → the agent's own ASR (e.g. faster-whisper, local) | CPU time, no API keys | Nightly runs, robustness curves, the published benchmark |

The simulated mode is not a toy. It is how we **prove the statistics work**: we can set the true
error rate by hand and check that the harness recovers it (Lecture 03, fault injection).

---

## Exercises

1. Compute WER for reference `cancel my nine am` and hypothesis `cancel my nine a m please`. Then
   with a normaliser that maps `a m` → `am`. What changed and why does it matter?
2. Prove that WER is unbounded above by constructing a family of hypotheses whose WER → ∞.
3. A speech clip has $P_s = 0.02$. Your noise clip has $P_n = 0.5$. What $\alpha$ gives 10 dB SNR?
4. Design an entity parser test: list five surface forms of the same date that must all compare
   equal, and two that look similar but must not.
5. Sketch a case where system A has lower WER than system B but a higher entity error rate.

## Further reading

- Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft), the chapter on minimum edit
  distance. That is the derivation behind §1.2.
- Radford et al. (Whisper), §4 on text normalisation.
- Morris et al., "From WER and RIL to MER and WIL," 2004. Alternatives to WER and their
  trade-offs.
