"""Transactional row storage over WAL, LSM versions, and B+ tree indexes."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from redoubtdb.catalog import Catalog, IndexSchema, TableSchema
from redoubtdb.errors import (
    CommitPublicationError,
    ConstraintViolation,
    CorruptionError,
    SerializationFailure,
)
from redoubtdb.storage.bplus import BPlusTree
from redoubtdb.storage.codec import (
    decode_primary_key_value,
    decode_row,
    encode_primary_key_value,
    encode_row,
    identity_from_version_key,
    index_key,
    index_value_prefix,
    prefix_successor,
    row_identity,
    row_version_key,
    table_prefix,
    version_timestamp,
)
from redoubtdb.storage.lsm import LSMTree
from redoubtdb.storage.wal import WALRecordType, WriteAheadLog
from redoubtdb.txn.manager import (
    IsolationLevel,
    PendingWrite,
    Transaction,
    TransactionManager,
    TransactionState,
)
from redoubtdb.util import atomic_write_json, fsync_directory, read_json


class StorageEngine:
    """Expose MVCC row operations while hiding physical file formats."""

    CHECKPOINT_VERSION = 1

    def __init__(
        self,
        data_directory: Path | str,
        memtable_limit_bytes: int = 4 * 1024 * 1024,
        buffer_pool_pages: int = 64,
        wal_segment_size: int = 16 * 1024 * 1024,
        lock_timeout: float = 5.0,
    ) -> None:
        self.data_directory = Path(data_directory)
        self.data_directory.mkdir(parents=True, exist_ok=True)
        self.catalog = Catalog(self.data_directory)
        self.checkpoint_path = self.data_directory / "checkpoint.json"
        checkpoint = read_json(self.checkpoint_path, {})
        if checkpoint and checkpoint.get("format_version") != self.CHECKPOINT_VERSION:
            raise CorruptionError("unsupported checkpoint format")
        self._replay_lsn = int(checkpoint.get("replay_lsn", 0))
        checkpoint_timestamp = int(checkpoint.get("commit_timestamp", 0))
        self.lsm = LSMTree(
            self.data_directory / "lsm",
            memtable_limit_bytes=memtable_limit_bytes,
        )
        self.wal = WriteAheadLog(
            self.data_directory / "wal",
            segment_size=wal_segment_size,
        )
        self.transactions = TransactionManager(checkpoint_timestamp, lock_timeout)
        self._buffer_pool_pages = buffer_pool_pages
        self._indexes: dict[int, BPlusTree] = {}
        self._missing_indexes: list[IndexSchema] = []
        self._closed = False
        self._close_lock = threading.RLock()
        self._open_existing_indexes()
        self._recover()
        for index in self._missing_indexes:
            self._rebuild_index(index)
        self._missing_indexes.clear()

    def _index_path(self, index: IndexSchema) -> Path:
        return self.data_directory / "indexes" / f"index-{index.id}.pages"

    def _all_indexes(self) -> Iterator[IndexSchema]:
        for table in self.catalog.tables():
            yield from table.indexes

    def _open_existing_indexes(self) -> None:
        for index in self._all_indexes():
            path = self._index_path(index)
            if path.exists():
                self._indexes[index.id] = BPlusTree(path, self._buffer_pool_pages)
            else:
                self._missing_indexes.append(index)

    def _recover(self) -> None:
        pending: dict[int, list[dict[str, Any]]] = {}
        maximum_timestamp = self.transactions.current_timestamp
        for record in self.wal.records(self._replay_lsn):
            if record.record_type is WALRecordType.BEGIN:
                pending[record.transaction_id] = []
            elif record.record_type is WALRecordType.WRITE:
                pending.setdefault(record.transaction_id, []).append(record.payload)
            elif record.record_type is WALRecordType.ABORT:
                pending.pop(record.transaction_id, None)
            elif record.record_type is WALRecordType.COMMIT:
                commit_timestamp = int(record.payload["commit_timestamp"])
                for write in pending.pop(record.transaction_id, []):
                    self._apply_version(
                        int(write["table_id"]),
                        write["primary_key"],
                        write.get("row"),
                        commit_timestamp,
                    )
                maximum_timestamp = max(maximum_timestamp, commit_timestamp)
        self.transactions.advance_to(maximum_timestamp)

    def begin(self, isolation: IsolationLevel | str | None = None) -> Transaction:
        return self.transactions.begin(isolation)

    def _version_range(self, table_id: int, primary_key: int | str) -> tuple[bytes, bytes | None]:
        identity = row_identity(table_id, primary_key)
        return identity, prefix_successor(identity)

    def latest_version_timestamp(self, table_id: int, primary_key: int | str) -> int:
        start, end = self._version_range(table_id, primary_key)
        for key, _ in self.lsm.iter_range(start, end):
            return version_timestamp(key)
        return 0

    def committed_row(
        self,
        table_id: int,
        primary_key: int | str,
        snapshot_timestamp: int,
    ) -> tuple[dict[str, Any] | None, int]:
        start, end = self._version_range(table_id, primary_key)
        for key, value in self.lsm.iter_range(start, end):
            timestamp = version_timestamp(key)
            if timestamp <= snapshot_timestamp:
                return decode_row(value), timestamp
        return None, 0

    def read_row(
        self,
        table: TableSchema,
        primary_key: int | str,
        transaction: Transaction,
    ) -> tuple[dict[str, Any] | None, int]:
        transaction.assert_active()
        self.transactions.acquire_read(transaction, table.id)
        pending, row = transaction.pending_row(table.id, primary_key)
        if pending:
            write = transaction.writes[(table.id, primary_key)]
            return row, write.base_timestamp
        snapshot = transaction.snapshot_timestamp(self.transactions.current_timestamp)
        return self.committed_row(table.id, primary_key, snapshot)

    def _committed_scan(
        self,
        table: TableSchema,
        snapshot_timestamp: int,
    ) -> list[tuple[dict[str, Any], int]]:
        start = table_prefix(table.id)
        end = prefix_successor(start)
        current_identity: bytes | None = None
        selected: tuple[dict[str, Any] | None, int] | None = None
        rows: list[tuple[dict[str, Any], int]] = []
        for key, value in self.lsm.iter_range(start, end):
            identity = identity_from_version_key(key)
            if current_identity is not None and identity != current_identity:
                if selected is not None and selected[0] is not None:
                    rows.append((selected[0], selected[1]))
                selected = None
            current_identity = identity
            if selected is None:
                timestamp = version_timestamp(key)
                if timestamp <= snapshot_timestamp:
                    selected = (decode_row(value), timestamp)
        if selected is not None and selected[0] is not None:
            rows.append((selected[0], selected[1]))
        return rows

    def scan_table(
        self,
        table: TableSchema,
        transaction: Transaction,
    ) -> list[tuple[dict[str, Any], int]]:
        transaction.assert_active()
        self.transactions.acquire_read(transaction, table.id)
        snapshot = transaction.snapshot_timestamp(self.transactions.current_timestamp)
        committed = self._committed_scan(table, snapshot)
        primary_key_name = table.primary_key.name
        result: list[tuple[dict[str, Any], int]] = []
        seen: set[int | str] = set()
        for row, timestamp in committed:
            primary_key = row[primary_key_name]
            seen.add(primary_key)
            pending, replacement = transaction.pending_row(table.id, primary_key)
            if pending:
                if replacement is not None:
                    write = transaction.writes[(table.id, primary_key)]
                    result.append((replacement, write.base_timestamp))
            else:
                result.append((row, timestamp))
        for (table_id, primary_key), write in transaction.writes.items():
            if table_id == table.id and primary_key not in seen and write.row is not None:
                result.append((write.row, write.base_timestamp))
        return result

    def stage_insert(
        self,
        transaction: Transaction,
        table: TableSchema,
        row: dict[str, Any],
    ) -> None:
        validated = table.validate_row(row)
        primary_key = validated[table.primary_key.name]
        self.transactions.acquire_write(transaction, table.id, primary_key)
        snapshot = transaction.snapshot_timestamp(self.transactions.current_timestamp)
        existing, _ = self.committed_row(table.id, primary_key, snapshot)
        pending, pending_row = transaction.pending_row(table.id, primary_key)
        if (pending and pending_row is not None) or (not pending and existing is not None):
            raise ConstraintViolation(
                f"duplicate primary key {primary_key!r} for table {table.name}"
            )
        latest = self.latest_version_timestamp(table.id, primary_key)
        if latest > snapshot:
            raise SerializationFailure(
                f"row {table.name}[{primary_key!r}] changed after the transaction snapshot"
            )
        transaction.stage_write(PendingWrite(table.id, primary_key, validated, latest))

    def stage_update(
        self,
        transaction: Transaction,
        table: TableSchema,
        primary_key: int | str,
        row: dict[str, Any],
    ) -> None:
        validated = table.validate_row(row)
        if validated[table.primary_key.name] != primary_key:
            raise ConstraintViolation("updating a primary key is not supported")
        self.transactions.acquire_write(transaction, table.id, primary_key)
        snapshot = transaction.snapshot_timestamp(self.transactions.current_timestamp)
        latest = self.latest_version_timestamp(table.id, primary_key)
        if latest > snapshot and (table.id, primary_key) not in transaction.writes:
            raise SerializationFailure(
                f"row {table.name}[{primary_key!r}] changed after the transaction snapshot"
            )
        transaction.stage_write(PendingWrite(table.id, primary_key, validated, latest))

    def stage_delete(
        self,
        transaction: Transaction,
        table: TableSchema,
        primary_key: int | str,
    ) -> None:
        self.transactions.acquire_write(transaction, table.id, primary_key)
        snapshot = transaction.snapshot_timestamp(self.transactions.current_timestamp)
        latest = self.latest_version_timestamp(table.id, primary_key)
        if latest > snapshot and (table.id, primary_key) not in transaction.writes:
            raise SerializationFailure(
                f"row {table.name}[{primary_key!r}] changed after the transaction snapshot"
            )
        transaction.stage_write(PendingWrite(table.id, primary_key, None, latest))

    def _apply_version(
        self,
        table_id: int,
        primary_key: int | str,
        row: dict[str, Any] | None,
        commit_timestamp: int,
    ) -> None:
        key = row_version_key(table_id, primary_key, commit_timestamp)
        self.lsm.put(key, encode_row(row))
        if row is None:
            return
        table = self.catalog.table_by_id(table_id)
        for index in table.indexes:
            value = row.get(index.column)
            if value is None:
                continue
            tree = self._indexes.get(index.id)
            if tree is not None:
                tree.insert(index_key(value, primary_key), encode_primary_key_value(primary_key))

    def _check_unique_constraints(self, transaction: Transaction) -> None:
        latest_snapshot = self.transactions.current_timestamp
        for write in transaction.writes.values():
            if write.row is None:
                continue
            table = self.catalog.table_by_id(write.table_id)
            for index in table.indexes:
                if not index.unique:
                    continue
                value = write.row[index.column]
                if value is None:
                    continue
                self.transactions.acquire_unique(transaction, index.id, value)
                for candidate in self.index_candidates(index, "=", value):
                    if candidate == write.primary_key:
                        continue
                    row, _ = self.committed_row(table.id, candidate, latest_snapshot)
                    if row is not None and row[index.column] == value:
                        raise ConstraintViolation(
                            f"unique index {index.name} rejects value {value!r}"
                        )
                for other in transaction.writes.values():
                    if other is write or other.table_id != write.table_id or other.row is None:
                        continue
                    if other.primary_key != write.primary_key and other.row[index.column] == value:
                        raise ConstraintViolation(
                            f"unique index {index.name} rejects value {value!r}"
                        )

    def commit(self, transaction: Transaction) -> int:
        transaction.assert_active()
        with self.transactions.commit_lock:
            if not transaction.writes:
                timestamp = self.transactions.current_timestamp
                self.transactions.finish(transaction, TransactionState.COMMITTED)
                return timestamp
            durable = False
            try:
                for write in transaction.writes.values():
                    latest = self.latest_version_timestamp(write.table_id, write.primary_key)
                    if latest != write.base_timestamp:
                        table = self.catalog.table_by_id(write.table_id)
                        raise SerializationFailure(
                            f"write conflict on {table.name}[{write.primary_key!r}]"
                        )
                self._check_unique_constraints(transaction)
                commit_timestamp = self.transactions.allocate_commit_timestamp()
                batch: list[tuple[WALRecordType, int, dict[str, Any]]] = [
                    (WALRecordType.BEGIN, transaction.id, {})
                ]
                batch.extend(
                    (
                        WALRecordType.WRITE,
                        transaction.id,
                        {
                            "table_id": write.table_id,
                            "primary_key": write.primary_key,
                            "row": write.row,
                        },
                    )
                    for write in transaction.writes.values()
                )
                batch.append(
                    (
                        WALRecordType.COMMIT,
                        transaction.id,
                        {"commit_timestamp": commit_timestamp},
                    )
                )
                self.wal.append_batch(batch, force=True)
                durable = True
                for write in transaction.writes.values():
                    self._apply_version(
                        write.table_id,
                        write.primary_key,
                        write.row,
                        commit_timestamp,
                    )
            except Exception as error:
                if transaction.state is TransactionState.ACTIVE:
                    state = TransactionState.COMMITTED if durable else TransactionState.ABORTED
                    self.transactions.finish(transaction, state)
                if durable:
                    raise CommitPublicationError(
                        "commit is durable but in-memory publication failed; reopen the database"
                    ) from error
                raise
            self.transactions.finish(transaction, TransactionState.COMMITTED)
            return commit_timestamp

    def rollback(self, transaction: Transaction) -> None:
        transaction.assert_active()
        if transaction.writes:
            self.wal.append(WALRecordType.ABORT, transaction.id, {}, force=False)
        self.transactions.finish(transaction, TransactionState.ABORTED)

    def index_candidates(
        self,
        index: IndexSchema,
        operator: str,
        value: Any,
    ) -> list[int | str]:
        tree = self._indexes[index.id]
        prefix = index_value_prefix(value)
        after_prefix = prefix_successor(prefix)
        if operator == "=":
            start, end = prefix, after_prefix
        elif operator == ">":
            start, end = after_prefix, None
        elif operator == ">=":
            start, end = prefix, None
        elif operator == "<":
            start, end = None, prefix
        elif operator == "<=":
            start, end = None, after_prefix
        else:
            return []
        seen: set[int | str] = set()
        result: list[int | str] = []
        for _, encoded_primary_key in tree.range(start, end):
            primary_key = decode_primary_key_value(encoded_primary_key)
            if primary_key not in seen:
                seen.add(primary_key)
                result.append(primary_key)
        return result

    def index_scan(
        self,
        table: TableSchema,
        index: IndexSchema,
        operator: str,
        value: Any,
        transaction: Transaction,
    ) -> list[tuple[dict[str, Any], int]]:
        self.transactions.acquire_read(transaction, table.id)
        rows: list[tuple[dict[str, Any], int]] = []
        for primary_key in self.index_candidates(index, operator, value):
            row, timestamp = self.read_row(table, primary_key, transaction)
            if row is not None:
                rows.append((row, timestamp))
        return rows

    def create_table(self, name: str, columns: list[Any]) -> TableSchema:
        with self.transactions.commit_lock:
            return self.catalog.create_table(name, columns)

    def create_index(
        self,
        name: str,
        table_name: str,
        column_name: str,
        unique: bool = False,
    ) -> IndexSchema:
        with self.transactions.commit_lock:
            table = self.catalog.table(table_name)
            column = table.column(column_name)
            if unique:
                seen: set[Any] = set()
                for row, _ in self._committed_scan(table, self.transactions.current_timestamp):
                    value = row[column.name]
                    if value is not None and value in seen:
                        raise ConstraintViolation(
                            f"cannot create unique index {name}; duplicate value {value!r}"
                        )
                    if value is not None:
                        seen.add(value)
            index = self.catalog.create_index(name, table_name, column.name, unique)
            self._rebuild_index(index)
            return index

    def _rebuild_index(self, index: IndexSchema) -> None:
        table = self.catalog.table_by_id(index.table_id)
        final_path = self._index_path(index)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = final_path.with_name(
            f".{final_path.name}.{uuid.uuid4().hex}.building"
        )
        tree = BPlusTree(temporary_path, self._buffer_pool_pages)
        try:
            for row, _ in self._committed_scan(table, self.transactions.current_timestamp):
                value = row[index.column]
                if value is not None:
                    primary_key = row[table.primary_key.name]
                    tree.insert(
                        index_key(value, primary_key),
                        encode_primary_key_value(primary_key),
                    )
            tree.close()
            os.replace(temporary_path, final_path)
            journal = temporary_path.with_suffix(temporary_path.suffix + ".journal")
            if journal.exists():
                journal.unlink()
            fsync_directory(final_path.parent)
        except Exception:
            try:
                tree.close()
            finally:
                for candidate in (
                    temporary_path,
                    temporary_path.with_suffix(temporary_path.suffix + ".journal"),
                ):
                    if candidate.exists():
                        candidate.unlink()
            raise
        existing = self._indexes.pop(index.id, None)
        if existing is not None:
            existing.close()
        self._indexes[index.id] = BPlusTree(final_path, self._buffer_pool_pages)

    def checkpoint(self) -> dict[str, int]:
        with self.transactions.commit_lock:
            self.lsm.flush()
            for tree in self._indexes.values():
                tree.flush()
            replay_lsn = self.wal.last_lsn
            checkpoint_lsn = self.wal.append(
                WALRecordType.CHECKPOINT,
                0,
                {
                    "replay_lsn": replay_lsn,
                    "commit_timestamp": self.transactions.current_timestamp,
                },
                force=True,
            )
            atomic_write_json(
                self.checkpoint_path,
                {
                    "format_version": self.CHECKPOINT_VERSION,
                    "replay_lsn": replay_lsn,
                    "checkpoint_lsn": checkpoint_lsn,
                    "commit_timestamp": self.transactions.current_timestamp,
                },
            )
            pruned = self.wal.prune_before(replay_lsn)
            self._replay_lsn = replay_lsn
            return {
                "replay_lsn": replay_lsn,
                "checkpoint_lsn": checkpoint_lsn,
                "segments_pruned": pruned,
            }

    def metrics(self) -> dict[str, Any]:
        return {
            "commit_timestamp": self.transactions.current_timestamp,
            "active_transactions": self.transactions.active_count(),
            "wal_bytes": self.wal.size_bytes(),
            "last_lsn": self.wal.last_lsn,
            "lsm": self.lsm.metrics(),
            "indexes": {
                index.name: self._indexes[index.id].validate()
                for index in self._all_indexes()
            },
        }

    def close(self, checkpoint: bool = True) -> None:
        with self._close_lock:
            if self._closed:
                return
            if checkpoint:
                self.checkpoint()
            for tree in self._indexes.values():
                tree.close()
            self.lsm.close()
            self.wal.close()
            self._closed = True

    def __enter__(self) -> StorageEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
