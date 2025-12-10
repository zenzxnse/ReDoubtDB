"""Name binding, selectivity estimation, and physical plan selection."""

from __future__ import annotations

import math
from dataclasses import replace

from redoubtdb.catalog import Catalog, ColumnStats, IndexSchema, TableSchema
from redoubtdb.errors import BindError
from redoubtdb.planner.nodes import (
    AggregatePlan,
    DeletePlan,
    FilterPlan,
    HashJoinPlan,
    IndexScanPlan,
    InsertPlan,
    LimitPlan,
    NestedLoopJoinPlan,
    Plan,
    PrimaryKeyLookupPlan,
    ProjectionPlan,
    SeqScanPlan,
    SortPlan,
    UpdatePlan,
    ValuesPlan,
)
from redoubtdb.sql.ast import (
    BinaryOp,
    ColumnRef,
    Delete,
    Expression,
    FunctionCall,
    Insert,
    IsNull,
    Literal,
    Parameter,
    Select,
    SelectItem,
    Star,
    Statement,
    UnaryOp,
    Update,
    expression_name,
)

INVERTED_OPERATOR = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}
AGGREGATE_FUNCTIONS = {"avg", "count", "max", "min", "sum"}
SCALAR_FUNCTIONS = {"abs", "coalesce", "length", "lower", "upper"}


def expression_references(expression: Expression) -> set[str | None]:
    if isinstance(expression, ColumnRef):
        return {expression.table}
    if isinstance(expression, (Literal, Parameter, Star)):
        return set()
    if isinstance(expression, UnaryOp):
        return expression_references(expression.operand)
    if isinstance(expression, IsNull):
        return expression_references(expression.expression)
    if isinstance(expression, BinaryOp):
        return expression_references(expression.left) | expression_references(expression.right)
    if isinstance(expression, FunctionCall):
        result: set[str | None] = set()
        for argument in expression.arguments:
            result |= expression_references(argument)
        return result
    return set()


def split_conjuncts(expression: Expression | None) -> list[Expression]:
    if isinstance(expression, BinaryOp) and expression.operator.upper() == "AND":
        return split_conjuncts(expression.left) + split_conjuncts(expression.right)
    return [] if expression is None else [expression]


def combine_conjuncts(expressions: list[Expression]) -> Expression | None:
    if not expressions:
        return None
    result = expressions[0]
    for expression in expressions[1:]:
        result = BinaryOp(result, "AND", expression)
    return result


class Planner:
    """Bind statements and choose executable physical operators."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def plan(self, statement: Statement) -> Plan:
        if isinstance(statement, Select):
            return self._select(statement)
        if isinstance(statement, Insert):
            return self._insert(statement)
        if isinstance(statement, Update):
            return self._update(statement)
        if isinstance(statement, Delete):
            return self._delete(statement)
        raise BindError(f"statement {type(statement).__name__} does not have a physical plan")

    @staticmethod
    def _aliases_for_table(table: TableSchema, alias: str) -> dict[str, TableSchema]:
        return {alias: table}

    def _bind_expression(
        self,
        expression: Expression,
        aliases: dict[str, TableSchema],
        allow_star: bool = False,
        allow_aggregate: bool = False,
    ) -> None:
        if isinstance(expression, ColumnRef):
            if expression.table is not None:
                table = aliases.get(expression.table)
                if table is None:
                    raise BindError(f"table or alias {expression.table} is not in the query")
                table.column(expression.name)
                return
            matches = [
                table
                for table in aliases.values()
                if self._has_column(table, expression.name)
            ]
            if not matches:
                raise BindError(f"column {expression.name} does not exist")
            if len(matches) > 1:
                raise BindError(f"column {expression.name} is ambiguous")
            return
        if isinstance(expression, Star):
            if not allow_star:
                raise BindError("star is only valid in the SELECT list")
            if expression.table is not None and expression.table not in aliases:
                raise BindError(f"table or alias {expression.table} is not in the query")
            return
        if isinstance(expression, (Literal, Parameter)):
            return
        if isinstance(expression, UnaryOp):
            self._bind_expression(expression.operand, aliases)
            return
        if isinstance(expression, IsNull):
            self._bind_expression(expression.expression, aliases)
            return
        if isinstance(expression, BinaryOp):
            self._bind_expression(expression.left, aliases)
            self._bind_expression(expression.right, aliases)
            return
        if isinstance(expression, FunctionCall):
            name = expression.name.lower()
            if name in AGGREGATE_FUNCTIONS:
                if not allow_aggregate:
                    raise BindError("aggregates must be top-level SELECT expressions")
                if len(expression.arguments) != 1:
                    raise BindError(f"aggregate {expression.name} needs one argument")
                argument = expression.arguments[0]
                if isinstance(argument, Star):
                    if name != "count":
                        raise BindError("only COUNT accepts star")
                else:
                    self._bind_expression(argument, aliases)
                return
            if name not in SCALAR_FUNCTIONS:
                raise BindError(f"unknown scalar function {expression.name}")
            for argument in expression.arguments:
                self._bind_expression(argument, aliases)
            return
        raise BindError(f"unsupported expression {type(expression).__name__}")

    @staticmethod
    def _has_column(table: TableSchema, name: str) -> bool:
        return any(column.name == name for column in table.columns)

    @staticmethod
    def _row_count(table: TableSchema) -> float:
        return float(table.stats.row_count if table.stats.analyzed_at else 1000)

    def _selectivity(self, table: TableSchema, expression: Expression | None) -> float:
        if expression is None:
            return 1.0
        if isinstance(expression, BinaryOp):
            operator = expression.operator.upper()
            if operator == "AND":
                left = self._selectivity(table, expression.left)
                right = self._selectivity(table, expression.right)
                return max(0.001, left * right)
            if operator == "OR":
                left = self._selectivity(table, expression.left)
                right = self._selectivity(table, expression.right)
                return min(1.0, left + right - left * right)
            candidate = self._sargable(expression, table, None)
            if candidate is not None:
                _, column, normalized_operator, value = candidate
                stats = table.stats.columns.get(column)
                if normalized_operator == "=" and stats and stats.distinct_count:
                    return max(1 / max(stats.distinct_count, 1), 0.001)
                if normalized_operator in {"<", "<=", ">", ">="}:
                    if stats and isinstance(value, Literal):
                        estimated = self._range_selectivity(stats, normalized_operator, value.value)
                        if estimated is not None:
                            return estimated
                    return 0.33
                if normalized_operator == "!=":
                    return 0.9
        if isinstance(expression, IsNull):
            if table.stats.row_count:
                column = expression.expression
                if isinstance(column, ColumnRef):
                    stats = table.stats.columns.get(column.name)
                    if stats:
                        value = stats.null_count / table.stats.row_count
                        return 1 - value if expression.negated else value
            return 0.1
        return 0.5

    @staticmethod
    def _range_selectivity(stats: ColumnStats, operator: str, value: object) -> float | None:
        minimum, maximum = stats.minimum, stats.maximum
        if minimum is None or maximum is None or minimum == maximum:
            return None
        try:
            fraction = (value - minimum) / (maximum - minimum)
        except TypeError:
            return None
        fraction = max(0.0, min(1.0, float(fraction)))
        return max(0.001, 1 - fraction if operator in {">", ">="} else fraction)

    @staticmethod
    def _sargable(
        expression: Expression,
        table: TableSchema,
        alias: str | None,
    ) -> tuple[IndexSchema | None, str, str, Expression] | None:
        if not isinstance(expression, BinaryOp) or expression.operator not in {
            "=",
            "<",
            "<=",
            ">",
            ">=",
        }:
            return None
        column: ColumnRef | None = None
        value: Expression | None = None
        operator = expression.operator
        if isinstance(expression.left, ColumnRef) and isinstance(
            expression.right, (Literal, Parameter)
        ):
            column, value = expression.left, expression.right
        elif isinstance(expression.right, ColumnRef) and isinstance(
            expression.left, (Literal, Parameter)
        ):
            column, value = expression.right, expression.left
            operator = INVERTED_OPERATOR[operator]
        if column is None or value is None:
            return None
        if alias is not None and column.table not in {None, alias, table.name}:
            return None
        if not any(candidate.name == column.name for candidate in table.columns):
            return None
        indexes = table.indexes_for_column(column.name)
        return (indexes[0] if indexes else None, column.name, operator, value)

    def _scan(
        self,
        table: TableSchema,
        alias: str,
        predicate: Expression | None,
    ) -> Plan:
        base_rows = self._row_count(table)
        estimated_rows = max(1.0, base_rows * self._selectivity(table, predicate))
        sequential_cost = base_rows
        best: tuple[IndexSchema, str, Expression, float] | None = None
        for conjunct in split_conjuncts(predicate):
            candidate = self._sargable(conjunct, table, alias)
            if candidate is None:
                continue
            index, column, operator, value = candidate
            if column == table.primary_key.name and operator == "=":
                return PrimaryKeyLookupPlan(
                    1.0,
                    math.log2(max(base_rows, 2.0)),
                    table,
                    alias,
                    value,
                    predicate,
                )
            if index is None:
                continue
            index_cost = math.log2(max(base_rows, 2.0)) + estimated_rows * 2.5
            if (
                not table.stats.analyzed_at or index_cost < sequential_cost
            ) and (best is None or index_cost < best[3]):
                best = index, operator, value, index_cost
        if best is not None:
            index, operator, value, cost = best
            return IndexScanPlan(
                estimated_rows,
                cost,
                table,
                alias,
                index,
                operator,
                value,
                predicate,
            )
        return SeqScanPlan(estimated_rows, sequential_cost, table, alias, predicate)

    def _select(self, statement: Select) -> Plan:
        aliases: dict[str, TableSchema] = {}
        ordered_aliases: list[tuple[str, TableSchema]] = []
        if statement.from_table is not None:
            table = self.catalog.table(statement.from_table.name)
            alias = statement.from_table.effective_name
            aliases[alias] = table
            ordered_aliases.append((alias, table))
            for join in statement.joins:
                joined = self.catalog.table(join.table.name)
                joined_alias = join.table.effective_name
                if joined_alias in aliases:
                    raise BindError(f"duplicate table alias {joined_alias}")
                aliases[joined_alias] = joined
                ordered_aliases.append((joined_alias, joined))
        for item in statement.items:
            self._bind_expression(
                item.expression,
                aliases,
                allow_star=True,
                allow_aggregate=True,
            )
        if statement.where is not None:
            self._bind_expression(statement.where, aliases)
        visible_aliases: dict[str, TableSchema] = {}
        if ordered_aliases:
            first_alias, first_table = ordered_aliases[0]
            visible_aliases[first_alias] = first_table
        for join, (joined_alias, joined_table) in zip(
            statement.joins,
            ordered_aliases[1:],
            strict=True,
        ):
            visible_aliases[joined_alias] = joined_table
            self._bind_expression(join.condition, visible_aliases)
        for order in statement.order_by:
            expression = self._resolve_order_alias(order.expression, statement.items)
            self._bind_expression(expression, aliases)
        if statement.limit is not None:
            self._bind_expression(statement.limit, {})
        aggregate_items = [
            item
            for item in statement.items
            if isinstance(item.expression, FunctionCall)
            and item.expression.name.lower() in AGGREGATE_FUNCTIONS
        ]
        if aggregate_items and len(aggregate_items) != len(statement.items):
            raise BindError("aggregate queries cannot mix aggregate and scalar select items")
        if aggregate_items and statement.order_by:
            raise BindError("ORDER BY is not supported on aggregate queries")
        if aggregate_items and statement.limit is not None:
            raise BindError("LIMIT is not supported on aggregate queries")
        local_predicates: dict[str, list[Expression]] = {alias: [] for alias in aliases}
        for conjunct in split_conjuncts(statement.where):
            references = expression_references(conjunct)
            if len(references) == 1 and None not in references:
                alias = next(iter(references))
                if alias in local_predicates:
                    local_predicates[alias].append(conjunct)
            elif references == {None} and len(aliases) == 1:
                only_alias = next(iter(aliases))
                local_predicates[only_alias].append(conjunct)
        if statement.from_table is None:
            current: Plan = ValuesPlan(1.0, 1.0)
        else:
            first_alias, first_table = ordered_aliases[0]
            current = self._scan(
                first_table,
                first_alias,
                combine_conjuncts(local_predicates[first_alias]),
            )
            joined_aliases = {first_alias}
            for join, (right_alias, right_table) in zip(
                statement.joins,
                ordered_aliases[1:],
                strict=True,
            ):
                right = self._scan(
                    right_table,
                    right_alias,
                    combine_conjuncts(local_predicates[right_alias]),
                )
                keys = self._hash_join_keys(join.condition, joined_aliases, right_alias)
                estimated = max(1.0, current.estimated_rows * right.estimated_rows * 0.1)
                if keys is not None:
                    left_key, right_key = keys
                    current = HashJoinPlan(
                        estimated,
                        current.cost + right.cost + current.estimated_rows + right.estimated_rows,
                        current,
                        right,
                        join.condition,
                        left_key,
                        right_key,
                        build_right=right.estimated_rows <= current.estimated_rows,
                    )
                else:
                    current = NestedLoopJoinPlan(
                        estimated,
                        current.cost + right.cost + current.estimated_rows * right.estimated_rows,
                        current,
                        right,
                        join.condition,
                    )
                joined_aliases.add(right_alias)
        if statement.where is not None:
            current = FilterPlan(
                max(1.0, current.estimated_rows * 0.5),
                current.cost + current.estimated_rows,
                current,
                statement.where,
            )
        if aggregate_items:
            items = tuple(
                SelectItem(item.expression, item.alias or expression_name(item.expression))
                for item in statement.items
            )
            return AggregatePlan(
                1.0,
                current.cost + current.estimated_rows,
                current,
                items,
            )
        resolved_order = tuple(
            replace(order, expression=self._resolve_order_alias(order.expression, statement.items))
            for order in statement.order_by
        )
        if resolved_order:
            current = SortPlan(
                current.estimated_rows,
                current.cost
                + current.estimated_rows * math.log2(max(2.0, current.estimated_rows)),
                current,
                resolved_order,
            )
        if statement.limit is not None:
            if isinstance(statement.limit, Literal) and isinstance(
                statement.limit.value,
                int,
            ):
                estimated_limit = statement.limit.value
            else:
                estimated_limit = current.estimated_rows
            current = LimitPlan(
                min(current.estimated_rows, max(0.0, float(estimated_limit))),
                current.cost,
                current,
                statement.limit,
            )
        expanded = self._expand_stars(statement.items, ordered_aliases)
        return ProjectionPlan(current.estimated_rows, current.cost, current, expanded)

    @staticmethod
    def _resolve_order_alias(expression: Expression, items: tuple[SelectItem, ...]) -> Expression:
        if isinstance(expression, ColumnRef) and expression.table is None:
            for item in items:
                if item.alias == expression.name:
                    return item.expression
        return expression

    @staticmethod
    def _expand_stars(
        items: tuple[SelectItem, ...],
        tables: list[tuple[str, TableSchema]],
    ) -> tuple[SelectItem, ...]:
        column_counts: dict[str, int] = {}
        for _, table in tables:
            for column in table.columns:
                column_counts[column.name] = column_counts.get(column.name, 0) + 1
        expanded: list[SelectItem] = []
        for item in items:
            if not isinstance(item.expression, Star):
                alias = item.alias or expression_name(item.expression)
                expanded.append(SelectItem(item.expression, alias))
                continue
            selected_tables = [
                (alias, table)
                for alias, table in tables
                if item.expression.table is None or alias == item.expression.table
            ]
            if not selected_tables and not tables:
                raise BindError("SELECT * needs a FROM clause")
            for alias, table in selected_tables:
                for column in table.columns:
                    label = (
                        f"{alias}.{column.name}"
                        if item.expression.table is None and column_counts[column.name] > 1
                        else column.name
                    )
                    expanded.append(SelectItem(ColumnRef(column.name, alias), label))
        return tuple(expanded)

    @staticmethod
    def _hash_join_keys(
        condition: Expression,
        left_aliases: set[str],
        right_alias: str,
    ) -> tuple[Expression, Expression] | None:
        if not isinstance(condition, BinaryOp) or condition.operator != "=":
            return None
        if not isinstance(condition.left, ColumnRef) or not isinstance(condition.right, ColumnRef):
            return None
        if condition.left.table in left_aliases and condition.right.table == right_alias:
            return condition.left, condition.right
        if condition.right.table in left_aliases and condition.left.table == right_alias:
            return condition.right, condition.left
        return None

    def _insert(self, statement: Insert) -> InsertPlan:
        table = self.catalog.table(statement.table)
        columns = statement.columns or tuple(column.name for column in table.columns)
        if len(set(columns)) != len(columns):
            raise BindError("INSERT column names must be unique")
        for column in columns:
            table.column(column)
        for row in statement.rows:
            if len(row) != len(columns):
                raise BindError("INSERT row has a different value count than its column list")
            for expression in row:
                self._bind_expression(expression, {})
        row_count = float(len(statement.rows))
        return InsertPlan(row_count, row_count, table, columns, statement.rows)

    def _update(self, statement: Update) -> UpdatePlan:
        table = self.catalog.table(statement.table)
        aliases = {table.name: table}
        seen: set[str] = set()
        for column, expression in statement.assignments:
            table.column(column)
            if column in seen:
                raise BindError(f"column {column} is assigned more than once")
            seen.add(column)
            self._bind_expression(expression, aliases)
        if statement.where is not None:
            self._bind_expression(statement.where, aliases)
        scan = self._scan(table, table.name, statement.where)
        return UpdatePlan(scan.estimated_rows, scan.cost, table, scan, statement.assignments)

    def _delete(self, statement: Delete) -> DeletePlan:
        table = self.catalog.table(statement.table)
        aliases = {table.name: table}
        if statement.where is not None:
            self._bind_expression(statement.where, aliases)
        scan = self._scan(table, table.name, statement.where)
        return DeletePlan(scan.estimated_rows, scan.cost, table, scan)
