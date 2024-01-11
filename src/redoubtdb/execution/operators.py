"""Pull-based physical row operators."""

from __future__ import annotations

import functools
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

from redoubtdb.errors import BindError
from redoubtdb.execution.expressions import evaluate, predicate_matches
from redoubtdb.planner.nodes import (
    FilterPlan,
    HashJoinPlan,
    IndexScanPlan,
    LimitPlan,
    NestedLoopJoinPlan,
    Plan,
    PrimaryKeyLookupPlan,
    SeqScanPlan,
    SortPlan,
    ValuesPlan,
)
from redoubtdb.storage.engine import StorageEngine
from redoubtdb.txn.manager import Transaction


def qualify(alias: str, row: dict[str, Any]) -> dict[str, Any]:
    return {f"{alias}.{column}": value for column, value in row.items()}


class RowOperator:
    """Iterator-producing physical operator."""

    def __iter__(self) -> Iterator[dict[str, Any]]:
        raise NotImplementedError


class ValuesOperator(RowOperator):
    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield {}


class SeqScanOperator(RowOperator):
    def __init__(
        self,
        plan: SeqScanPlan,
        storage: StorageEngine,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.storage = storage
        self.transaction = transaction
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row, _ in self.storage.scan_table(self.plan.table, self.transaction):
            qualified = qualify(self.plan.alias, row)
            if predicate_matches(self.plan.predicate, qualified, self.parameters):
                yield qualified


class IndexScanOperator(RowOperator):
    def __init__(
        self,
        plan: IndexScanPlan,
        storage: StorageEngine,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.storage = storage
        self.transaction = transaction
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        value = evaluate(self.plan.value, {}, self.parameters)
        if value is None:
            return
        rows = self.storage.index_scan(
            self.plan.table,
            self.plan.index,
            self.plan.operator,
            value,
            self.transaction,
        )
        for row, _ in rows:
            qualified = qualify(self.plan.alias, row)
            if predicate_matches(self.plan.predicate, qualified, self.parameters):
                yield qualified


class PrimaryKeyLookupOperator(RowOperator):
    def __init__(
        self,
        plan: PrimaryKeyLookupPlan,
        storage: StorageEngine,
        transaction: Transaction,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.storage = storage
        self.transaction = transaction
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        primary_key = evaluate(self.plan.value, {}, self.parameters)
        if primary_key is None:
            return
        row, _ = self.storage.read_row(self.plan.table, primary_key, self.transaction)
        if row is None:
            return
        qualified = qualify(self.plan.alias, row)
        if predicate_matches(self.plan.predicate, qualified, self.parameters):
            yield qualified


class FilterOperator(RowOperator):
    def __init__(
        self,
        plan: FilterPlan,
        child: RowOperator,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.child = child
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row in self.child:
            if predicate_matches(self.plan.predicate, row, self.parameters):
                yield row


class HashJoinOperator(RowOperator):
    def __init__(
        self,
        plan: HashJoinPlan,
        left: RowOperator,
        right: RowOperator,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.left = left
        self.right = right
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.plan.build_right:
            buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            for row in self.right:
                key = evaluate(self.plan.right_key, row, self.parameters)
                if key is not None:
                    buckets[key].append(row)
            for left_row in self.left:
                key = evaluate(self.plan.left_key, left_row, self.parameters)
                if key is None:
                    continue
                for right_row in buckets.get(key, []):
                    joined = left_row | right_row
                    if predicate_matches(self.plan.condition, joined, self.parameters):
                        yield joined
            return
        buckets = defaultdict(list)
        for row in self.left:
            key = evaluate(self.plan.left_key, row, self.parameters)
            if key is not None:
                buckets[key].append(row)
        for right_row in self.right:
            key = evaluate(self.plan.right_key, right_row, self.parameters)
            if key is None:
                continue
            for left_row in buckets.get(key, []):
                joined = left_row | right_row
                if predicate_matches(self.plan.condition, joined, self.parameters):
                    yield joined


class NestedLoopJoinOperator(RowOperator):
    def __init__(
        self,
        plan: NestedLoopJoinPlan,
        left: RowOperator,
        right: RowOperator,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.left = left
        self.right = right
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        right_rows = list(self.right)
        for left_row in self.left:
            for right_row in right_rows:
                joined = left_row | right_row
                if predicate_matches(self.plan.condition, joined, self.parameters):
                    yield joined


class SortOperator(RowOperator):
    def __init__(
        self,
        plan: SortPlan,
        child: RowOperator,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.child = child
        self.parameters = parameters

    def _compare(self, left: dict[str, Any], right: dict[str, Any]) -> int:
        for item in self.plan.order_by:
            left_value = evaluate(item.expression, left, self.parameters)
            right_value = evaluate(item.expression, right, self.parameters)
            if left_value is None and right_value is None:
                continue
            if left_value is None:
                return 1
            if right_value is None:
                return -1
            result = (left_value > right_value) - (left_value < right_value)
            if result:
                return -result if item.descending else result
        return 0

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rows = list(self.child)
        rows.sort(key=functools.cmp_to_key(self._compare))
        yield from rows


class LimitOperator(RowOperator):
    def __init__(
        self,
        plan: LimitPlan,
        child: RowOperator,
        parameters: Sequence[Any],
    ) -> None:
        self.plan = plan
        self.child = child
        self.parameters = parameters

    def __iter__(self) -> Iterator[dict[str, Any]]:
        limit = evaluate(self.plan.limit, {}, self.parameters)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise BindError("LIMIT needs a non-negative integer")
        for position, row in enumerate(self.child):
            if position >= limit:
                return
            yield row


def build_operator(
    plan: Plan,
    storage: StorageEngine,
    transaction: Transaction,
    parameters: Sequence[Any],
) -> RowOperator:
    """Build an operator tree that mirrors a physical plan tree."""

    if isinstance(plan, ValuesPlan):
        return ValuesOperator()
    if isinstance(plan, SeqScanPlan):
        return SeqScanOperator(plan, storage, transaction, parameters)
    if isinstance(plan, PrimaryKeyLookupPlan):
        return PrimaryKeyLookupOperator(plan, storage, transaction, parameters)
    if isinstance(plan, IndexScanPlan):
        return IndexScanOperator(plan, storage, transaction, parameters)
    if isinstance(plan, FilterPlan):
        return FilterOperator(
            plan,
            build_operator(plan.child, storage, transaction, parameters),
            parameters,
        )
    if isinstance(plan, HashJoinPlan):
        return HashJoinOperator(
            plan,
            build_operator(plan.left, storage, transaction, parameters),
            build_operator(plan.right, storage, transaction, parameters),
            parameters,
        )
    if isinstance(plan, NestedLoopJoinPlan):
        return NestedLoopJoinOperator(
            plan,
            build_operator(plan.left, storage, transaction, parameters),
            build_operator(plan.right, storage, transaction, parameters),
            parameters,
        )
    if isinstance(plan, SortPlan):
        return SortOperator(
            plan,
            build_operator(plan.child, storage, transaction, parameters),
            parameters,
        )
    if isinstance(plan, LimitPlan):
        return LimitOperator(
            plan,
            build_operator(plan.child, storage, transaction, parameters),
            parameters,
        )
    raise BindError(f"plan node {type(plan).__name__} is not a row operator")
