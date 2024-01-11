"""Typed SQL abstract syntax tree."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class Statement:
    """Marker base for SQL statements."""


class Expression:
    """Marker base for scalar expressions."""


@dataclass(frozen=True, slots=True)
class Literal(Expression):
    value: Any


@dataclass(frozen=True, slots=True)
class Parameter(Expression):
    position: int


@dataclass(frozen=True, slots=True)
class ColumnRef(Expression):
    name: str
    table: str | None = None


@dataclass(frozen=True, slots=True)
class Star(Expression):
    table: str | None = None


@dataclass(frozen=True, slots=True)
class UnaryOp(Expression):
    operator: str
    operand: Expression


@dataclass(frozen=True, slots=True)
class BinaryOp(Expression):
    left: Expression
    operator: str
    right: Expression


@dataclass(frozen=True, slots=True)
class IsNull(Expression):
    expression: Expression
    negated: bool = False


@dataclass(frozen=True, slots=True)
class FunctionCall(Expression):
    name: str
    arguments: tuple[Expression, ...]


@dataclass(frozen=True, slots=True)
class ColumnDefinition:
    name: str
    type_name: str
    nullable: bool = True
    primary_key: bool = False


@dataclass(frozen=True, slots=True)
class SelectItem:
    expression: Expression
    alias: str | None = None


@dataclass(frozen=True, slots=True)
class TableRef:
    name: str
    alias: str | None = None

    @property
    def effective_name(self) -> str:
        return self.alias or self.name


@dataclass(frozen=True, slots=True)
class JoinClause:
    table: TableRef
    condition: Expression
    join_type: str = "INNER"


@dataclass(frozen=True, slots=True)
class OrderItem:
    expression: Expression
    descending: bool = False


@dataclass(frozen=True, slots=True)
class CreateTable(Statement):
    name: str
    columns: tuple[ColumnDefinition, ...]


@dataclass(frozen=True, slots=True)
class CreateIndex(Statement):
    name: str
    table: str
    column: str
    unique: bool = False


@dataclass(frozen=True, slots=True)
class Insert(Statement):
    table: str
    columns: tuple[str, ...] | None
    rows: tuple[tuple[Expression, ...], ...]


@dataclass(frozen=True, slots=True)
class Select(Statement):
    items: tuple[SelectItem, ...]
    from_table: TableRef | None = None
    joins: tuple[JoinClause, ...] = ()
    where: Expression | None = None
    order_by: tuple[OrderItem, ...] = ()
    limit: Expression | None = None


@dataclass(frozen=True, slots=True)
class Update(Statement):
    table: str
    assignments: tuple[tuple[str, Expression], ...]
    where: Expression | None = None


@dataclass(frozen=True, slots=True)
class Delete(Statement):
    table: str
    where: Expression | None = None


@dataclass(frozen=True, slots=True)
class Begin(Statement):
    isolation_level: str | None = None


@dataclass(frozen=True, slots=True)
class Commit(Statement):
    pass


@dataclass(frozen=True, slots=True)
class Rollback(Statement):
    pass


@dataclass(frozen=True, slots=True)
class Analyze(Statement):
    table: str | None = None


@dataclass(frozen=True, slots=True)
class Checkpoint(Statement):
    pass


@dataclass(frozen=True, slots=True)
class Explain(Statement):
    statement: Statement
    analyze: bool = False


@dataclass(frozen=True, slots=True)
class ShowTables(Statement):
    pass


@dataclass(frozen=True, slots=True)
class Describe(Statement):
    table: str


def expression_name(expression: Expression) -> str:
    """Create a stable output name for an unaliased expression."""

    if isinstance(expression, ColumnRef):
        return expression.name
    if isinstance(expression, Star):
        return "*"
    if isinstance(expression, FunctionCall):
        return expression.name.lower()
    return "expression"
