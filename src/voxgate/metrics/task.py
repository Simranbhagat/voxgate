"""Task success as an outcome check on the end-of-call world (Lecture 04)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

Row = dict[str, Any]
Tables = dict[str, list[Row]]


class RowRef(BaseModel):
    table: str
    row: Row


class TaskResult(BaseModel):
    success: bool
    missing: list[RowRef] = []  # expected patterns no distinct row could satisfy
    violations: list[RowRef] = []  # actual end-world rows that matched a forbidden pattern


def row_matches(pattern: Row, row: Row) -> bool:
    """Subset match: every key in `pattern` is in `row` with an equal value (Lecture 04 §3.1)."""
    return all(k in row and row[k] == v for k, v in pattern.items())


def _augment(p: int, adj: list[list[int]], owner: dict[int, int], seen: set[int]) -> bool:
    for r in adj[p]:
        if r in seen:
            continue
        seen.add(r)
        if r not in owner or _augment(owner[r], adj, owner, seen):
            owner[r] = p
            return True
    return False


def _max_matching(patterns: list[Row], rows: list[Row]) -> dict[int, int]:
    """Maximum bipartite matching pattern -> distinct row (Kuhn's augmenting paths)."""
    adj = [[i for i, r in enumerate(rows) if row_matches(p, r)] for p in patterns]
    owner: dict[int, int] = {}  # row -> pattern
    for p in range(len(patterns)):
        _augment(p, adj, owner, set())
    return {p: r for r, p in owner.items()}


def match_patterns(patterns: list[Row], rows: list[Row]) -> dict[int, int] | None:
    """Assign each pattern a *distinct* matching row, or return None if impossible.

    Returns {pattern_index: row_index}. Not greedy: a greedy pass can hand a general pattern the
    only row a specific pattern could use (Lecture 04 §3.2), so we use augmenting paths.
    """
    m = _max_matching(patterns, rows)
    return dict(sorted(m.items())) if len(m) == len(patterns) else None


def check_task_success(end_world: Tables, expected: Tables, forbidden: Tables) -> TaskResult:
    missing: list[RowRef] = []
    for table, patterns in expected.items():
        rows = end_world.get(table, [])
        m = _max_matching(patterns, rows)
        missing += [RowRef(table=table, row=dict(p)) for i, p in enumerate(patterns) if i not in m]
    violations: list[RowRef] = []
    for table, patterns in forbidden.items():
        for row in end_world.get(table, []):
            if any(row_matches(p, row) for p in patterns):
                violations.append(RowRef(table=table, row=dict(row)))
    return TaskResult(
        success=not missing and not violations, missing=missing, violations=violations
    )


def is_vacuous(initial_world: Tables, expected: Tables) -> bool:
    """True iff an agent that does nothing would already pass the expected-state check."""
    return check_task_success(initial_world, expected, {}).missing == []
