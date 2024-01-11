"""Physical plan execution and DML staging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from redoubtdb.execution.expressions import evaluate
from redoubtdb.execution.operators import build_operator
from redoubtdb.planner.nodes import (
    AggregatePlan,
    DeletePlan,
    InsertPlan,
    Plan,
    ProjectionPlan,
    UpdatePlan,
)
from redoubtdb.sql.ast import FunctionCall, Star
from redoubtdb.storage.engine import StorageEngine
from redoubtdb.txn.manager import Transaction


@dataclass(slots=True)
class ExecutionResult:
    command: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0


class Executor:
    """Turn a physical plan into rows or staged transactional writes."""

    def __init__(self, storage: StorageEngine) -> None:
        self.storage = storage

    def execute(
        self,
        plan: Plan,
        transaction: Transaction,
        parameters: Sequence[Any] = (),
    ) -> ExecutionResult:
        if isinstance(plan, ProjectionPlan):
            return self._select(plan, transaction, parameters)
        if isinstance(plan, AggregatePlan):
            return self._aggregate(plan, transaction, parameters)
        if isinstance(plan, InsertPlan):
            return self._insert(plan, transaction, parameters)
        if isinstance(plan, UpdatePlan):
            return self._update(plan, transaction, parameters)
        if isinstance(plan, DeletePlan):
            return self._delete(plan, transaction, parameters)
        raise TypeError(f"cannot execute plan {type(plan).__name__}")

    def _select(
        self,
        plan: ProjectionPlan,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> ExecutionResult:
        source = build_operator(plan.child, self.storage, transaction, parameters)
        columns = [item.alias or "expression" for item in plan.items]
        rows = [
            [evaluate(item.expression, row, parameters) for item in plan.items]
            for row in source
        ]
        return ExecutionResult("SELECT", columns, rows, len(rows))

    def _aggregate(
        self,
        plan: AggregatePlan,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> ExecutionResult:
        source = build_operator(plan.child, self.storage, transaction, parameters)
        columns = [item.alias or "aggregate" for item in plan.items]
        states: list[dict[str, Any]] = [
            {"count": 0, "total": 0, "minimum": None, "maximum": None}
            for _ in plan.items
        ]
        functions: list[FunctionCall] = []
        for item in plan.items:
            function = item.expression
            if not isinstance(function, FunctionCall):
                raise TypeError("aggregate plan contains a scalar expression")
            functions.append(function)
        for row in source:
            for index, function in enumerate(functions):
                name = function.name.lower()
                argument = function.arguments[0]
                if name == "count" and isinstance(argument, Star):
                    states[index]["count"] += 1
                    continue
                value = evaluate(argument, row, parameters)
                if value is None:
                    continue
                state = states[index]
                state["count"] += 1
                if name in {"sum", "avg"}:
                    state["total"] += value
                if name == "min" and (
                    state["minimum"] is None or value < state["minimum"]
                ):
                    state["minimum"] = value
                if name == "max" and (
                    state["maximum"] is None or value > state["maximum"]
                ):
                    state["maximum"] = value
        values: list[Any] = []
        for function, state in zip(functions, states, strict=True):
            name = function.name.lower()
            if name == "count":
                values.append(state["count"])
            elif name == "sum":
                values.append(state["total"] if state["count"] else None)
            elif name == "avg":
                values.append(
                    state["total"] / state["count"] if state["count"] else None
                )
            elif name == "min":
                values.append(state["minimum"])
            elif name == "max":
                values.append(state["maximum"])
            else:
                raise TypeError(f"unsupported aggregate {name}")
        return ExecutionResult("SELECT", columns, [values], 1)

    def _insert(
        self,
        plan: InsertPlan,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> ExecutionResult:
        count = 0
        for expressions in plan.rows:
            values = [evaluate(expression, {}, parameters) for expression in expressions]
            row = {column.name: None for column in plan.table.columns}
            row.update(dict(zip(plan.columns, values, strict=True)))
            self.storage.stage_insert(transaction, plan.table, row)
            count += 1
        return ExecutionResult("INSERT", row_count=count)

    def _update(
        self,
        plan: UpdatePlan,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> ExecutionResult:
        source = build_operator(plan.child, self.storage, transaction, parameters)
        alias = plan.table.name
        primary_key_name = plan.table.primary_key.name
        count = 0
        for raw in source:
            row = {
                column.name: raw[f"{alias}.{column.name}"]
                for column in plan.table.columns
            }
            changes = {
                column: evaluate(expression, raw, parameters)
                for column, expression in plan.assignments
            }
            updated = row | changes
            primary_key = row[primary_key_name]
            self.storage.stage_update(transaction, plan.table, primary_key, updated)
            count += 1
        return ExecutionResult("UPDATE", row_count=count)

    def _delete(
        self,
        plan: DeletePlan,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> ExecutionResult:
        source = build_operator(plan.child, self.storage, transaction, parameters)
        primary_key_name = plan.table.primary_key.name
        count = 0
        for raw in source:
            primary_key = raw[f"{plan.table.name}.{primary_key_name}"]
            self.storage.stage_delete(transaction, plan.table, primary_key)
            count += 1
        return ExecutionResult("DELETE", row_count=count)
