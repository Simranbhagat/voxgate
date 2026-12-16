"""The world an agent acts on, and the registry that records every tool call (Lecture 04 §1–2)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

Row = dict[str, Any]
Tables = dict[str, list[Row]]


def _matches(where: Row, row: Row) -> bool:
    return all(k in row and row[k] == v for k, v in where.items())


class World:
    """In-memory tables of rows. Schema (the set of table names) is fixed at construction."""

    def __init__(self, tables: Tables) -> None:
        self._tables: Tables = copy.deepcopy(tables)

    def _table(self, table: str) -> list[Row]:
        if table not in self._tables:
            raise KeyError(f"unknown table {table!r}")
        return self._tables[table]

    def snapshot(self) -> Tables:
        """An independent copy of every table. Mutating it must not affect the world."""
        return copy.deepcopy(self._tables)

    def select(self, table: str, **where: Any) -> list[Row]:
        """Rows whose fields include every `where` key with an equal value (copies)."""
        return [dict(r) for r in self._table(table) if _matches(where, r)]

    def insert(self, table: str, row: Row) -> None:
        self._table(table).append(copy.deepcopy(row))

    def update(self, table: str, where: Row, changes: Row) -> int:
        """Apply `changes` to every row matching `where`. Returns how many rows changed."""
        n = 0
        for row in self._table(table):
            if _matches(where, row):
                row.update(copy.deepcopy(changes))
                n += 1
        return n


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None
    side_effecting: bool = False


class UnknownToolError(KeyError):
    """Raised when an agent calls a tool that was never registered."""


ToolFn = Callable[..., Any]  # called as fn(world, **args)


class ToolRegistry:
    """The only door between an agent and the world. Every call through it is recorded."""

    def __init__(self, world: World) -> None:
        self.world = world
        self._tools: dict[str, tuple[ToolFn, bool]] = {}
        self._calls: list[ToolCallRecord] = []

    def register(self, name: str, fn: ToolFn, *, side_effecting: bool) -> None:
        if name in self._tools:
            raise ValueError(f"tool {name!r} already registered")
        self._tools[name] = (fn, side_effecting)

    def call(self, name: str, args: dict[str, Any]) -> Any:
        args = copy.deepcopy(args)
        if name not in self._tools:
            self._calls.append(ToolCallRecord(name=name, args=args, error="unknown tool"))
            raise UnknownToolError(name)
        fn, side_effecting = self._tools[name]
        try:
            result = fn(self.world, **copy.deepcopy(args))
        except Exception as exc:
            self._calls.append(
                ToolCallRecord(
                    name=name,
                    args=args,
                    error=f"{type(exc).__name__}: {exc}",
                    side_effecting=side_effecting,
                )
            )
            raise
        self._calls.append(
            ToolCallRecord(
                name=name, args=args, result=copy.deepcopy(result), side_effecting=side_effecting
            )
        )
        return result

    @property
    def calls(self) -> list[ToolCallRecord]:
        return [c.model_copy(deep=True) for c in self._calls]
