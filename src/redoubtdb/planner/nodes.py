"""Physical plan node definitions and text rendering."""

from __future__ import annotations

from dataclasses import dataclass

from redoubtdb.catalog import IndexSchema, TableSchema
from redoubtdb.sql.ast import Expression, OrderItem, SelectItem


@dataclass(slots=True)
class Plan:
    estimated_rows: float
    cost: float

    def children(self) -> tuple[Plan, ...]:
        return ()

    def label(self) -> str:
        return type(self).__name__.removesuffix("Plan")


@dataclass(slots=True)
class ValuesPlan(Plan):
    pass


@dataclass(slots=True)
class SeqScanPlan(Plan):
    table: TableSchema
    alias: str
    predicate: Expression | None = None

    def label(self) -> str:
        return f"SeqScan table={self.table.name} alias={self.alias}"


@dataclass(slots=True)
class PrimaryKeyLookupPlan(Plan):
    table: TableSchema
    alias: str
    value: Expression
    predicate: Expression | None = None

    def label(self) -> str:
        return f"PrimaryKeyLookup table={self.table.name} key={self.table.primary_key.name}=?"


@dataclass(slots=True)
class IndexScanPlan(Plan):
    table: TableSchema
    alias: str
    index: IndexSchema
    operator: str
    value: Expression
    predicate: Expression | None = None

    def label(self) -> str:
        return (
            f"IndexScan table={self.table.name} index={self.index.name} "
            f"constraint={self.index.column}{self.operator}?"
        )


@dataclass(slots=True)
class FilterPlan(Plan):
    child: Plan
    predicate: Expression

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class HashJoinPlan(Plan):
    left: Plan
    right: Plan
    condition: Expression
    left_key: Expression
    right_key: Expression
    build_right: bool = True

    def children(self) -> tuple[Plan, ...]:
        return (self.left, self.right)

    def label(self) -> str:
        side = "right" if self.build_right else "left"
        return f"HashJoin type=inner build={side}"


@dataclass(slots=True)
class NestedLoopJoinPlan(Plan):
    left: Plan
    right: Plan
    condition: Expression

    def children(self) -> tuple[Plan, ...]:
        return (self.left, self.right)

    def label(self) -> str:
        return "NestedLoopJoin type=inner"


@dataclass(slots=True)
class SortPlan(Plan):
    child: Plan
    order_by: tuple[OrderItem, ...]

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class LimitPlan(Plan):
    child: Plan
    limit: Expression

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class ProjectionPlan(Plan):
    child: Plan
    items: tuple[SelectItem, ...]

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class AggregatePlan(Plan):
    child: Plan
    items: tuple[SelectItem, ...]

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class InsertPlan(Plan):
    table: TableSchema
    columns: tuple[str, ...]
    rows: tuple[tuple[Expression, ...], ...]


@dataclass(slots=True)
class UpdatePlan(Plan):
    table: TableSchema
    child: Plan
    assignments: tuple[tuple[str, Expression], ...]

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


@dataclass(slots=True)
class DeletePlan(Plan):
    table: TableSchema
    child: Plan

    def children(self) -> tuple[Plan, ...]:
        return (self.child,)


def explain_plan(plan: Plan) -> list[str]:
    """Render a deterministic indented physical plan."""

    lines: list[str] = []

    def visit(node: Plan, depth: int) -> None:
        estimate = f"rows={node.estimated_rows:.2f} cost={node.cost:.2f}"
        lines.append(f"{'  ' * depth}{node.label()} ({estimate})")
        for child in node.children():
            visit(child, depth + 1)

    visit(plan, 0)
    return lines
