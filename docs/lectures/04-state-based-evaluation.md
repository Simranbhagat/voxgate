# Lecture 04 — State-Based Evaluation: Worlds, Tools and Outcome Checks

> **Milestone:** M1 (first part) · **Assignment:** [A1](../assignments/A1-world-and-task-success.md)
> **After this lecture you should be able to:** model an agent's environment as a small world that
> tools mutate, write an outcome check that accepts every valid conversation and rejects every
> invalid one, and spot three ways such checks silently lie.

---

## 1. Why the world comes first

Lecture 03 argued that task success is a question for the **database**, not a judge. For that to
work, the agent's actions have to *land somewhere we can inspect*. So before any caller, channel or
agent exists, we build the world:

```
           ┌──────────── ToolRegistry ────────────┐
agent ───► │ book_table(...)  → mutates World │ ───► every call recorded
           │ find_slots(...)        → reads World   │      (name, args, result, error)
           └────────────────────────────────────────┘
                                 │
                          World (tables of rows)
                                 │
                 end-of-call snapshot ──► check_task_success(expected, forbidden)
```

Two properties make this the foundation:

- **The agent can only change the world through tools.** If it says "you're booked!" but never
  called `book_table`, the world is unchanged and the trial fails. This catches the most
  common voice-agent failure there is, *claiming* an action it never took, and no judge is needed.
- **Every call is recorded, including failed ones.** Tool-call scoring (A3) and failure
  attribution (M2) both read this log.

## 2. The world as tables of rows

Keep it boring: `dict[str, list[dict]]`, i.e. table name → list of rows. No ORM, no SQL. A restaurant
domain might have:

```yaml
initial_world:
  customers:     [{ id: C-1042, name: Maria Lopez, phone: 555-0142 }]
  slots:        [{ date: 2027-06-15, time: "15:00", free: true },
                 { date: 2027-06-16, time: "15:00", free: true }]
  reservations: []
```

The world must be **deep-copied** on construction. If two trials share one `initial_world` dict and
trial 1 books a slot, trial 2 starts with that slot taken. That's a classic eval bug: results that
depend on the *order* trials ran in. Nothing crashes. The scores are just quietly wrong.

## 3. The outcome check, precisely

A scenario declares two patterns over the **end** world:

- `expected_state`: rows that must exist.
- `forbidden_state`: rows that must not exist.

### 3.1 Row matching is *subset* matching

A pattern row `{customer_id: C-1042, date: 2027-06-15}` matches an actual row if **every key in
the pattern is present in the row with an equal value**. Extra keys in the row are fine. The agent
may legitimately write `created_at`, `confirmation_code` or a `notes` field we didn't predict.
Requiring an exact match would fail valid conversations, which pushes scenario authors to stop
specifying anything. That's the over-strict trap.

Formally, with pattern $q$ and row $r$ as finite maps:

$$\text{match}(q, r) \iff \forall k \in \text{dom}(q):\space k \in \text{dom}(r) \wedge q(k) = r(k)$$

### 3.2 Multiplicity: the matching problem

Suppose a caller books **two** reservations, so `expected_state` has two pattern rows. Each pattern
must be satisfied by a **distinct** actual row. One booking must not count twice.

It's tempting to go pattern by pattern and take the first row that matches. That is **greedy**, and
it's wrong:

```
patterns:  A = {customer: P1}                 B = {customer: P1, time: "15:00"}
rows:      r1 = {customer: P1, time: "15:00"}  r2 = {customer: P1, time: "09:00"}

greedy:    A → r1 (first match).  B → ? r2 has the wrong time. FAIL.
correct:   A → r2, B → r1.  Both satisfied. SUCCESS.
```

Greedy produces a **false failure**. The agent did the right thing and the harness blamed it. In
a gate, that's a false alarm, and the very thing evalgate's statistics work so hard to keep at 5%.
You can't fix with statistics a bug you put into the metric itself.

The right formulation is **bipartite matching**: patterns on one side, rows on the other, an edge
wherever `match(q, r)`. The expected state is satisfied iff a matching exists that covers every
pattern. The standard algorithm is *augmenting paths* (Kuhn's algorithm): for each pattern, try to
find a free row, or *re-route* an already-assigned pattern to a different row to make room. It's
$O(P \cdot E)$, which is trivial at scenario sizes. Implementing it is the core of A1.

### 3.3 Forbidden state is existential

A forbidden pattern is violated if **any** end-world row matches it. No matching is needed; one
bad row is enough.

### 3.4 Three ways an outcome check lies

| Lie | Example | Defence |
|---|---|---|
| **Vacuous success** | The expected row already exists in `initial_world`, so a silent agent "passes" | A suite-lint check: the expected state must *not* already be satisfied by the initial world |
| **False failure** | Greedy matching (§3.2), or exact-match instead of subset (§3.1) | Bipartite matching; subset semantics |
| **Surface-form mismatch** | Agent writes `time: "3:00 PM"`, scenario expects `"15:00"` | Typed comparators (A3); for A1, scenarios use canonical forms and exact equality |

The first one deserves emphasis. **Always test that your metric can fail.** A test suite where a
do-nothing agent scores 100% tells you nothing. The `is_vacuous` check makes this a lint error
rather than a lesson learned in production.

## 4. Return a reason, not just a boolean

`check_task_success` returns a result object, not `bool`:

```python
TaskResult(
    success=False,
    missing=[{"customer_id": "C-1042", "date": "2027-06-15"}],  # unmatched expected patterns
    violations=[{"reservations": {...}}],
)  # forbidden rows that appeared
```

A failure you can't explain is a failure nobody fixes. `missing` and `violations` are the raw
material for failure attribution (M2): if the expected row is missing *and* the ASR output had the
wrong date, the cause was ASR.

---

## Exercises (answers in your A1 tests)

1. Construct a case with three patterns where greedy fails even if you try patterns in *every*
   order but always pick the first matching row. (Hint: you may not need one. Think about whether
   ordering alone can always rescue greedy.)
2. Is an empty `expected_state` a valid scenario? What should `is_vacuous` say about it, and why?
3. Why must forbidden checks run on the *end* world rather than on the tool-call log? Give a case
   where they disagree. (Hint: book, then cancel.)
4. A scenario's caller wants "any afternoon slot on the 15th". Can subset matching express that?
   What would you add, and why are we deferring it?

## Further reading

- Kuhn, "The Hungarian Method for the assignment problem," 1955. The augmenting-path idea.
- CLRS, chapter on maximum bipartite matching (the max-flow view).
- Yao et al., τ-bench, 2024. How they compare database states at the end of an episode.
