"""Database facade joining SQL, planning, execution, and session state."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from redoubtdb.catalog import ColumnSchema, ColumnStats, DataType, TableStats
from redoubtdb.errors import TransactionError
from redoubtdb.execution.executor import ExecutionResult, Executor
from redoubtdb.planner.nodes import explain_plan
from redoubtdb.planner.planner import Planner
from redoubtdb.sql.ast import (
    Analyze,
    Begin,
    Checkpoint,
    Commit,
    CreateIndex,
    CreateTable,
    Describe,
    Explain,
    Rollback,
    ShowTables,
    Statement,
)
from redoubtdb.sql.parser import parse_sql
from redoubtdb.storage.engine import StorageEngine
from redoubtdb.txn.manager import IsolationLevel, Transaction, TransactionState


@dataclass(slots=True)
class QueryResult:
    command: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    message: str = ""
    plan: list[str] = field(default_factory=list)
    transaction_state: str = "IDLE"
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "message": self.message,
            "plan": self.plan,
            "transaction_state": self.transaction_state,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class Session:
    """Connection-local transaction and isolation defaults."""

    def __init__(
        self,
        database: Database,
        default_isolation: IsolationLevel | str = IsolationLevel.READ_COMMITTED,
    ) -> None:
        self.database = database
        self.default_isolation = (
            default_isolation
            if isinstance(default_isolation, IsolationLevel)
            else IsolationLevel.parse(default_isolation)
        )
        self.transaction: Transaction | None = None
        self.closed = False

    @property
    def transaction_state(self) -> str:
        return "IDLE" if self.transaction is None else self.transaction.state.value

    def begin(self, isolation: IsolationLevel | str | None = None) -> Transaction:
        if self.closed:
            raise TransactionError("session is closed")
        if self.transaction is not None:
            raise TransactionError("a transaction is already active")
        self.transaction = self.database.storage.begin(isolation or self.default_isolation)
        return self.transaction

    def commit(self) -> int:
        if self.transaction is None:
            raise TransactionError("no transaction is active")
        if self.transaction.state is TransactionState.ABORTED:
            raise TransactionError("transaction is aborted; ROLLBACK is required")
        transaction = self.transaction
        try:
            return self.database.storage.commit(transaction)
        finally:
            self.transaction = None

    def rollback(self) -> None:
        if self.transaction is None:
            raise TransactionError("no transaction is active")
        transaction = self.transaction
        try:
            if transaction.state is TransactionState.ACTIVE:
                self.database.storage.rollback(transaction)
        finally:
            self.transaction = None

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
    ) -> list[QueryResult]:
        return self.database.execute(sql, parameters, self)

    def close(self) -> None:
        if self.closed:
            return
        if self.transaction is not None:
            if self.transaction.state is TransactionState.ACTIVE:
                self.rollback()
            else:
                self.transaction = None
        self.closed = True

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Database:
    """Top-level embedded API also used by each TCP server process."""

    def __init__(self, data_directory: Path | str, **storage_options: Any) -> None:
        self.storage = StorageEngine(data_directory, **storage_options)
        self.planner = Planner(self.storage.catalog)
        self.executor = Executor(self.storage)
        self._closed = False

    def session(
        self,
        default_isolation: IsolationLevel | str = IsolationLevel.READ_COMMITTED,
    ) -> Session:
        if self._closed:
            raise RuntimeError("database is closed")
        return Session(self, default_isolation)

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] = (),
        session: Session | None = None,
    ) -> list[QueryResult]:
        if self._closed:
            raise RuntimeError("database is closed")
        statements = parse_sql(sql)
        if not statements:
            return []
        owned_session = session is None
        active_session = session or self.session()
        try:
            return [
                self._timed_execute(statement, parameters, active_session)
                for statement in statements
            ]
        finally:
            if owned_session:
                active_session.close()

    def _timed_execute(
        self,
        statement: Statement,
        parameters: Sequence[Any],
        session: Session,
    ) -> QueryResult:
        started = time.perf_counter_ns()
        result = self._execute_statement(statement, parameters, session)
        result.elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        result.transaction_state = session.transaction_state
        return result

    def _execute_statement(
        self,
        statement: Statement,
        parameters: Sequence[Any],
        session: Session,
    ) -> QueryResult:
        if isinstance(statement, Begin):
            transaction = session.begin(statement.isolation_level)
            return QueryResult(
                "BEGIN",
                message=f"transaction {transaction.id} started at {transaction.start_timestamp}",
            )
        if isinstance(statement, Commit):
            timestamp = session.commit()
            return QueryResult("COMMIT", message=f"committed at timestamp {timestamp}")
        if isinstance(statement, Rollback):
            session.rollback()
            return QueryResult("ROLLBACK", message="transaction rolled back")
        if isinstance(statement, CreateTable):
            self._require_idle_for_ddl(session)
            columns = [
                ColumnSchema(
                    column.name,
                    DataType.parse(column.type_name),
                    column.nullable,
                    column.primary_key,
                )
                for column in statement.columns
            ]
            table = self.storage.create_table(statement.name, columns)
            return QueryResult("CREATE TABLE", message=f"created table {table.name}")
        if isinstance(statement, CreateIndex):
            self._require_idle_for_ddl(session)
            index = self.storage.create_index(
                statement.name,
                statement.table,
                statement.column,
                statement.unique,
            )
            return QueryResult("CREATE INDEX", message=f"created index {index.name}")
        if isinstance(statement, Analyze):
            self._require_idle_for_ddl(session)
            return self._analyze(statement)
        if isinstance(statement, Checkpoint):
            self._require_idle_for_ddl(session)
            details = self.storage.checkpoint()
            return QueryResult(
                "CHECKPOINT",
                columns=list(details),
                rows=[list(details.values())],
                row_count=1,
                message="checkpoint completed",
            )
        if isinstance(statement, ShowTables):
            rows = [
                [table.name, len(table.columns), len(table.indexes), table.stats.row_count]
                for table in self.storage.catalog.tables()
            ]
            return QueryResult(
                "SHOW TABLES",
                ["table", "columns", "indexes", "estimated_rows"],
                rows,
                len(rows),
            )
        if isinstance(statement, Describe):
            table = self.storage.catalog.table(statement.table)
            rows = [
                [
                    column.name,
                    column.data_type.value,
                    column.nullable,
                    column.primary_key,
                    ", ".join(index.name for index in table.indexes_for_column(column.name)),
                ]
                for column in table.columns
            ]
            return QueryResult(
                "DESCRIBE",
                ["column", "type", "nullable", "primary_key", "indexes"],
                rows,
                len(rows),
            )
        if isinstance(statement, Explain):
            plan = self.planner.plan(statement.statement)
            lines = explain_plan(plan)
            actual_rows = 0
            execution_ms = 0.0
            if statement.analyze:
                started = time.perf_counter_ns()
                executed = self._execute_plan(plan, parameters, session)
                execution_ms = (time.perf_counter_ns() - started) / 1_000_000
                actual_rows = executed.row_count
                lines.append(f"Actual (rows={actual_rows} execution_ms={execution_ms:.3f})")
            return QueryResult(
                "EXPLAIN ANALYZE" if statement.analyze else "EXPLAIN",
                ["plan"],
                [[line] for line in lines],
                len(lines),
                plan=lines,
            )
        plan = self.planner.plan(statement)
        return self._execute_plan(plan, parameters, session)

    @staticmethod
    def _require_idle_for_ddl(session: Session) -> None:
        if session.transaction is not None:
            raise TransactionError("DDL, ANALYZE, and CHECKPOINT require an idle session")

    def _execute_plan(
        self,
        plan: Any,
        parameters: Sequence[Any],
        session: Session,
    ) -> QueryResult:
        autocommit = session.transaction is None
        transaction = session.begin() if autocommit else session.transaction
        if transaction is None:
            raise TransactionError("failed to start a transaction")
        try:
            executed: ExecutionResult = self.executor.execute(plan, transaction, parameters)
            if autocommit:
                session.commit()
        except Exception:
            if autocommit and session.transaction is not None:
                session.rollback()
            elif (
                not autocommit
                and session.transaction is not None
                and session.transaction.state is TransactionState.ACTIVE
            ):
                self.storage.rollback(session.transaction)
            raise
        return QueryResult(
            executed.command,
            executed.columns,
            executed.rows,
            executed.row_count,
            message=(
                f"{executed.row_count} row{'s' if executed.row_count != 1 else ''}"
            ),
        )

    def _analyze(self, statement: Analyze) -> QueryResult:
        tables = (
            [self.storage.catalog.table(statement.table)]
            if statement.table is not None
            else self.storage.catalog.tables()
        )
        analyzed_rows = 0
        for table in tables:
            transaction = self.storage.begin(IsolationLevel.REPEATABLE_READ)
            try:
                rows = [row for row, _ in self.storage.scan_table(table, transaction)]
                self.storage.commit(transaction)
            except Exception:
                if transaction.state is TransactionState.ACTIVE:
                    self.storage.rollback(transaction)
                raise
            column_stats: dict[str, ColumnStats] = {}
            for column in table.columns:
                values = [row[column.name] for row in rows]
                non_null = [value for value in values if value is not None]
                column_stats[column.name] = ColumnStats(
                    distinct_count=len(set(non_null)),
                    null_count=len(values) - len(non_null),
                    minimum=min(non_null) if non_null else None,
                    maximum=max(non_null) if non_null else None,
                )
            stats = TableStats(
                row_count=len(rows),
                columns=column_stats,
                analyzed_at=self.storage.transactions.current_timestamp,
            )
            self.storage.catalog.update_stats(table.name, stats)
            analyzed_rows += len(rows)
        return QueryResult(
            "ANALYZE",
            row_count=analyzed_rows,
            message=f"analyzed {len(tables)} table{'s' if len(tables) != 1 else ''}",
        )

    def metrics(self) -> dict[str, Any]:
        return self.storage.metrics()

    def close(self, checkpoint: bool = True) -> None:
        if self._closed:
            return
        self.storage.close(checkpoint)
        self._closed = True

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
