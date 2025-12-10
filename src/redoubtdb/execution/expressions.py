"""SQL scalar and three-valued boolean expression evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from redoubtdb.errors import BindError, RedoubtError
from redoubtdb.sql.ast import (
    BinaryOp,
    ColumnRef,
    Expression,
    FunctionCall,
    IsNull,
    Literal,
    Parameter,
    Star,
    UnaryOp,
)


def _column_value(reference: ColumnRef, row: dict[str, Any]) -> Any:
    if reference.table is not None:
        key = f"{reference.table}.{reference.name}"
        if key not in row:
            raise BindError(f"column {key} is not available")
        return row[key]
    matches = [
        value
        for key, value in row.items()
        if key.rsplit(".", 1)[-1] == reference.name
    ]
    if not matches:
        raise BindError(f"column {reference.name} is not available")
    if len(matches) > 1:
        raise BindError(f"column {reference.name} is ambiguous")
    return matches[0]


def _and(left: Any, right: Any) -> bool | None:
    if left is False or right is False:
        return False
    if left is None or right is None:
        return None
    return bool(left and right)


def _or(left: Any, right: Any) -> bool | None:
    if left is True or right is True:
        return True
    if left is None or right is None:
        return None
    return bool(left or right)


def evaluate(
    expression: Expression,
    row: dict[str, Any],
    parameters: Sequence[Any] = (),
) -> Any:
    """Evaluate an expression with SQL NULL propagation."""

    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, Parameter):
        try:
            return parameters[expression.position]
        except IndexError as error:
            raise BindError(f"missing parameter {expression.position + 1}") from error
    if isinstance(expression, ColumnRef):
        return _column_value(expression, row)
    if isinstance(expression, Star):
        raise BindError("star cannot be evaluated as a scalar")
    if isinstance(expression, IsNull):
        result = evaluate(expression.expression, row, parameters) is None
        return not result if expression.negated else result
    if isinstance(expression, UnaryOp):
        value = evaluate(expression.operand, row, parameters)
        if expression.operator == "NOT":
            return None if value is None else not bool(value)
        if value is None:
            return None
        if expression.operator == "+":
            return +value
        if expression.operator == "-":
            return -value
        raise BindError(f"unsupported unary operator {expression.operator}")
    if isinstance(expression, BinaryOp):
        left = evaluate(expression.left, row, parameters)
        right = evaluate(expression.right, row, parameters)
        operator = expression.operator.upper()
        if operator == "AND":
            return _and(left, right)
        if operator == "OR":
            return _or(left, right)
        if left is None or right is None:
            return None
        if operator == "=":
            return left == right
        if operator == "!=":
            return left != right
        if operator == "<":
            return left < right
        if operator == "<=":
            return left <= right
        if operator == ">":
            return left > right
        if operator == ">=":
            return left >= right
        if operator == "+":
            return left + right
        if operator == "-":
            return left - right
        if operator == "*":
            return left * right
        if operator == "/":
            if right == 0:
                raise RedoubtError("division by zero")
            return left / right
        if operator == "%":
            if right == 0:
                raise RedoubtError("division by zero")
            return left % right
        if operator == "||":
            return str(left) + str(right)
        raise BindError(f"unsupported binary operator {expression.operator}")
    if isinstance(expression, FunctionCall):
        name = expression.name.lower()
        values = [evaluate(argument, row, parameters) for argument in expression.arguments]
        if name == "coalesce":
            return next((value for value in values if value is not None), None)
        if any(value is None for value in values):
            return None
        if name == "lower" and len(values) == 1:
            return str(values[0]).lower()
        if name == "upper" and len(values) == 1:
            return str(values[0]).upper()
        if name == "length" and len(values) == 1:
            return len(values[0])
        if name == "abs" and len(values) == 1:
            return abs(values[0])
        raise BindError(f"unsupported function or argument count: {expression.name}")
    raise BindError(f"cannot evaluate {type(expression).__name__}")


def predicate_matches(
    expression: Expression | None,
    row: dict[str, Any],
    parameters: Sequence[Any] = (),
) -> bool:
    if expression is None:
        return True
    return evaluate(expression, row, parameters) is True
