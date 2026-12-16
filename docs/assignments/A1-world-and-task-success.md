# Assignment A1 — The World and Task Success

> **Lecture:** [04 — State-based evaluation](../lectures/04-state-based-evaluation.md)
> **Milestone:** M1, part 1 of 3 · **Estimated time:** 3–5 hours
> **Done when:** `pytest` is green (41 tests), `ruff check .` is clean, and you've answered the
> review questions at the bottom.

## Setup

```bash
cd ~/Projects/personal/voxgate
source .venv/bin/activate
pytest            # 39 failing, 2 passing: that's your starting line
```

## What you're building

| File | Implement | Tests |
|---|---|---|
| `src/voxgate/metrics/task.py` | `row_matches`, `match_patterns`, `check_task_success`, `is_vacuous` | `tests/metrics/test_task.py` |
| `src/voxgate/world.py` | `World`, `ToolRegistry` | `tests/test_world.py` |
| `src/voxgate/models.py` | `Scenario` validation, `load_scenario` | `tests/test_models.py` |

**Suggested order:** `task.py` → `world.py` → `models.py`. `task.py` is the intellectual core. The
other two are mostly plumbing, but the plumbing has eval-specific traps.

## The rules

1. **Keep the signatures.** The tests are the spec. If you think a test is wrong, say so in review
   rather than editing it. You may well be right, and arguing it is part of the exercise.
2. **No new dependencies.** Standard library + pydantic + pyyaml only.
3. **Don't copy a matching algorithm from the internet.** Derive it from Lecture 04 §3.2. Reading
   CLRS is fine.

## Spec details the tests check

### `metrics/task.py`
- `row_matches(pattern, row)`: subset semantics. `None` is a value, not a wildcard.
- `match_patterns(patterns, rows)`: returns `{pattern_idx: row_idx}` with *distinct* rows, or
  `None`. It must find an assignment whenever one exists. A randomised test checks you against
  brute force on 300 instances, so greedy will fail it.
- `check_task_success(end_world, expected, forbidden)`:
  - `missing` has exactly `(#patterns − size of the largest matching)` entries per table. Which
    unmatched patterns you report is up to you.
  - A table in `expected` that is absent from `end_world` counts as empty.
  - `violations` lists each offending **actual row** once, even if it matches several forbidden
    patterns.
  - Must not mutate its inputs.
- `is_vacuous(initial_world, expected)`: true iff a do-nothing agent passes the expected-state
  check. Work out for yourself what that implies for an empty `expected` before reading the test.

### `world.py`
- `World` deep-copies on construction, and `select` / `snapshot` return copies. Why it matters:
  Lecture 04 §2.
- Unknown table → `KeyError` on `select`, `insert` and `update`.
- `ToolRegistry.call(name, args)` calls `fn(world, **args)` and records a `ToolCallRecord`:
  - On success: `result` set, `error` None.
  - If the tool raises: record `error` (include the exception message), then **re-raise**.
  - Unknown tool: record the attempt, then raise `UnknownToolError`.
  - Recorded `args` are a copy, so later mutation by the caller can't rewrite history.
- `calls` returns a copy. Nobody outside the registry can edit the log.
- Registering a name twice → `ValueError`.

### `models.py`
- Add a pydantic validator (look up `model_validator`) that raises `ValueError` when:
  - `expected_state` or `forbidden_state` names a table missing from `initial_world`. The message
    must include the table name.
  - the scenario is vacuous. The message must include the word `vacuous`.
- `load_scenario(path)`: read YAML with `yaml.safe_load` (never `yaml.load`, which can construct
  arbitrary Python objects) and build a `Scenario`.

### YAML traps (read before you debug `test_load_example_scenario`)
- `date: 2026-03-15` unquoted becomes a `datetime.date`, not a string. That's fine and the test
  expects it, but it means `"2026-03-15" != date(2026, 3, 15)`. Scenario authors must be
  consistent. A3's typed comparators remove this footgun.
- `time: 15:00` **unquoted** is the integer `900` in YAML 1.1 (base-60 notation). That's why the
  example quotes every time. A surface-form bug like this would make every booking scenario fail
  and look like an agent regression. It's a perfect case for Lecture 04 §3.4.

## Hints (read only if stuck for more than 30 minutes)

<details><summary>Hint 1: matching</summary>

Keep `owner: dict[row_idx, pattern_idx]`. To place pattern `p`, walk the rows it matches. If a row
is free, take it. If it's owned by `q`, try to *recursively re-place `q`* somewhere else, and take
the row if that works. Track rows visited in this attempt so you don't loop forever.
</details>

<details><summary>Hint 2: missing count</summary>

If you run the placement for every pattern (not stopping at the first failure), the patterns that
end up without a row are exactly the deficit of a maximum matching.
</details>

<details><summary>Hint 3: recording a failing tool call</summary>

Append the record *before* calling the tool, then fill in `result` or `error`. Think about what
the log should contain if the tool raises, and what if it never returns.
</details>

## Review questions (answer in your PR description)

1. What is the time complexity of your `match_patterns`? Is it fine for 10 patterns × 50 rows? For
   10,000 × 10,000?
2. Give a scenario where checking the tool-call log instead of the end world would give the wrong
   answer (Lecture 04 exercise 3).
3. The tests treat "no expected rows" as vacuous. Argue for or against that design. What kind of
   scenario does it make harder to write, and how would you support it?
4. Name one more way an outcome check can lie that isn't in the §3.4 table.

## When you're done

Run `pytest && ruff check .`, then tell me. I'll review your code like a senior reviewer: I'll
point at issues and ask questions rather than rewrite it. Then we move to **A2: scripted caller,
rule-based agent and the text-mode conversation loop.**
