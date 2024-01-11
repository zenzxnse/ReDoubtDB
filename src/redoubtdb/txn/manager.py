"""MVCC transaction state and monotonically increasing timestamps."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from redoubtdb.errors import TransactionError
from redoubtdb.txn.locks import LockManager, LockMode


class IsolationLevel(str, Enum):
    READ_COMMITTED = "READ COMMITTED"
    REPEATABLE_READ = "REPEATABLE READ"
    SERIALIZABLE = "SERIALIZABLE"

    @classmethod
    def parse(cls, value: str | None) -> IsolationLevel:
        if value is None:
            return cls.READ_COMMITTED
        normalized = " ".join(value.upper().replace("_", " ").split())
        try:
            return cls(normalized)
        except ValueError as error:
            supported = ", ".join(item.value for item in cls)
            raise TransactionError(
                f"unsupported isolation level {value}; expected {supported}"
            ) from error


class TransactionState(str, Enum):
    ACTIVE = "ACTIVE"
    COMMITTED = "COMMITTED"
    ABORTED = "ABORTED"


@dataclass(slots=True)
class PendingWrite:
    table_id: int
    primary_key: int | str
    row: dict[str, Any] | None
    base_timestamp: int


@dataclass(slots=True)
class Transaction:
    id: int
    isolation: IsolationLevel
    start_timestamp: int
    state: TransactionState = TransactionState.ACTIVE
    writes: dict[tuple[int, int | str], PendingWrite] = field(default_factory=dict)

    def snapshot_timestamp(self, current_timestamp: int) -> int:
        if self.isolation is IsolationLevel.READ_COMMITTED:
            return current_timestamp
        return self.start_timestamp

    def assert_active(self) -> None:
        if self.state is not TransactionState.ACTIVE:
            raise TransactionError(f"transaction {self.id} is {self.state.value.lower()}")

    def stage_write(self, write: PendingWrite) -> None:
        self.assert_active()
        key = (write.table_id, write.primary_key)
        existing = self.writes.get(key)
        if existing is not None:
            write.base_timestamp = existing.base_timestamp
        self.writes[key] = write

    def pending_row(
        self,
        table_id: int,
        primary_key: int | str,
    ) -> tuple[bool, dict[str, Any] | None]:
        write = self.writes.get((table_id, primary_key))
        if write is None:
            return False, None
        return True, write.row


class TransactionManager:
    """Own active transactions, the commit clock, and lock lifetime."""

    def __init__(self, initial_timestamp: int = 0, lock_timeout: float = 5.0) -> None:
        self.lock_manager = LockManager(lock_timeout)
        self.commit_lock = threading.RLock()
        self._lock = threading.RLock()
        self._next_transaction_id = 1
        self._commit_timestamp = initial_timestamp
        self._active: dict[int, Transaction] = {}

    @property
    def current_timestamp(self) -> int:
        with self._lock:
            return self._commit_timestamp

    def advance_to(self, timestamp: int) -> None:
        with self._lock:
            self._commit_timestamp = max(self._commit_timestamp, timestamp)

    def begin(self, isolation: IsolationLevel | str | None = None) -> Transaction:
        level = (
            isolation
            if isinstance(isolation, IsolationLevel)
            else IsolationLevel.parse(isolation)
        )
        with self._lock:
            transaction = Transaction(
                id=self._next_transaction_id,
                isolation=level,
                start_timestamp=self._commit_timestamp,
            )
            self._next_transaction_id += 1
            self._active[transaction.id] = transaction
            return transaction

    def allocate_commit_timestamp(self) -> int:
        with self._lock:
            self._commit_timestamp += 1
            return self._commit_timestamp

    def acquire_read(self, transaction: Transaction, table_id: int) -> None:
        transaction.assert_active()
        if transaction.isolation is IsolationLevel.SERIALIZABLE:
            self.lock_manager.acquire(transaction.id, f"table:{table_id}", LockMode.SHARED)

    def acquire_write(self, transaction: Transaction, table_id: int, primary_key: Any) -> None:
        transaction.assert_active()
        if transaction.isolation is IsolationLevel.SERIALIZABLE:
            self.lock_manager.acquire(transaction.id, f"table:{table_id}", LockMode.EXCLUSIVE)
        else:
            self.lock_manager.acquire(
                transaction.id,
                f"table:{table_id}",
                LockMode.INTENT_EXCLUSIVE,
            )
        self.lock_manager.acquire(
            transaction.id,
            f"row:{table_id}:{primary_key!r}",
            LockMode.EXCLUSIVE,
        )

    def acquire_unique(
        self,
        transaction: Transaction,
        index_id: int,
        value: Any,
    ) -> None:
        self.lock_manager.acquire(
            transaction.id,
            f"unique:{index_id}:{value!r}",
            LockMode.EXCLUSIVE,
        )

    def finish(self, transaction: Transaction, state: TransactionState) -> None:
        with self._lock:
            transaction.assert_active()
            transaction.state = state
            self._active.pop(transaction.id, None)
        self.lock_manager.release_all(transaction.id)

    def oldest_snapshot(self) -> int:
        with self._lock:
            if not self._active:
                return self._commit_timestamp + 1
            return min(transaction.start_timestamp for transaction in self._active.values())

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)
