"""Persistent schemas, index definitions, and optimizer statistics."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from redoubtdb.errors import CatalogError, ConstraintViolation
from redoubtdb.util import atomic_write_json, read_json


class DataType(StrEnum):
    INTEGER = "INTEGER"
    TEXT = "TEXT"
    BOOLEAN = "BOOLEAN"

    @classmethod
    def parse(cls, value: str) -> DataType:
        try:
            return cls(value.upper())
        except ValueError as error:
            supported = ", ".join(item.value for item in cls)
            raise CatalogError(f"unsupported type {value}; expected one of {supported}") from error

    def validate(self, value: Any) -> bool:
        if value is None:
            return True
        if self is DataType.INTEGER:
            return isinstance(value, int) and not isinstance(value, bool)
        if self is DataType.TEXT:
            return isinstance(value, str)
        if self is DataType.BOOLEAN:
            return isinstance(value, bool)
        return False


@dataclass(frozen=True, slots=True)
class ColumnSchema:
    name: str
    data_type: DataType
    nullable: bool = True
    primary_key: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.data_type.value,
            "nullable": self.nullable,
            "primary_key": self.primary_key,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ColumnSchema:
        return cls(
            name=value["name"],
            data_type=DataType(value["type"]),
            nullable=bool(value["nullable"]),
            primary_key=bool(value["primary_key"]),
        )


@dataclass(frozen=True, slots=True)
class IndexSchema:
    id: int
    name: str
    table_id: int
    column: str
    unique: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "table_id": self.table_id,
            "column": self.column,
            "unique": self.unique,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> IndexSchema:
        return cls(
            id=int(value["id"]),
            name=value["name"],
            table_id=int(value["table_id"]),
            column=value["column"],
            unique=bool(value.get("unique", False)),
        )


@dataclass(slots=True)
class ColumnStats:
    distinct_count: int = 0
    null_count: int = 0
    minimum: Any = None
    maximum: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "distinct_count": self.distinct_count,
            "null_count": self.null_count,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ColumnStats:
        return cls(
            distinct_count=int(value.get("distinct_count", 0)),
            null_count=int(value.get("null_count", 0)),
            minimum=value.get("minimum"),
            maximum=value.get("maximum"),
        )


@dataclass(slots=True)
class TableStats:
    row_count: int = 0
    columns: dict[str, ColumnStats] = field(default_factory=dict)
    analyzed_at: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "columns": {name: stats.to_dict() for name, stats in self.columns.items()},
            "analyzed_at": self.analyzed_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TableStats:
        return cls(
            row_count=int(value.get("row_count", 0)),
            columns={
                name: ColumnStats.from_dict(stats)
                for name, stats in value.get("columns", {}).items()
            },
            analyzed_at=int(value.get("analyzed_at", 0)),
        )


@dataclass(slots=True)
class TableSchema:
    id: int
    name: str
    columns: list[ColumnSchema]
    indexes: list[IndexSchema] = field(default_factory=list)
    stats: TableStats = field(default_factory=TableStats)

    @property
    def primary_key(self) -> ColumnSchema:
        for column in self.columns:
            if column.primary_key:
                return column
        raise CatalogError(f"table {self.name} has no primary key")

    def column(self, name: str) -> ColumnSchema:
        normalized = name.lower()
        for column in self.columns:
            if column.name.lower() == normalized:
                return column
        raise CatalogError(f"column {name} does not exist in table {self.name}")

    def validate_row(self, row: dict[str, Any]) -> dict[str, Any]:
        known = {column.name for column in self.columns}
        unknown = set(row) - known
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ConstraintViolation(f"unknown columns for {self.name}: {names}")
        validated: dict[str, Any] = {}
        for column in self.columns:
            value = row.get(column.name)
            if value is None and (not column.nullable or column.primary_key):
                raise ConstraintViolation(f"column {self.name}.{column.name} cannot be NULL")
            if not column.data_type.validate(value):
                raise ConstraintViolation(
                    f"column {self.name}.{column.name} expects {column.data_type.value}"
                )
            if (
                column.data_type is DataType.INTEGER
                and value is not None
                and not -(2**63) <= value < 2**63
            ):
                raise ConstraintViolation(
                    f"column {self.name}.{column.name} is outside signed 64-bit range"
                )
            validated[column.name] = value
        return validated

    def indexes_for_column(self, column_name: str) -> list[IndexSchema]:
        return [index for index in self.indexes if index.column == column_name]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "columns": [column.to_dict() for column in self.columns],
            "indexes": [index.to_dict() for index in self.indexes],
            "stats": self.stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TableSchema:
        return cls(
            id=int(value["id"]),
            name=value["name"],
            columns=[ColumnSchema.from_dict(item) for item in value["columns"]],
            indexes=[IndexSchema.from_dict(item) for item in value.get("indexes", [])],
            stats=TableStats.from_dict(value.get("stats", {})),
        )


class Catalog:
    """Thread-safe catalog persisted by atomic JSON replacement."""

    FORMAT_VERSION = 1

    def __init__(self, data_directory: Path) -> None:
        self._path = data_directory / "catalog.json"
        self._lock = threading.RLock()
        document = read_json(self._path)
        if document is None:
            self._tables: dict[str, TableSchema] = {}
            self._next_table_id = 1
            self._next_index_id = 1
            self._persist()
        else:
            if document.get("format_version") != self.FORMAT_VERSION:
                raise CatalogError("unsupported catalog format")
            self._tables = {
                item["name"].lower(): TableSchema.from_dict(item)
                for item in document.get("tables", [])
            }
            self._next_table_id = int(document.get("next_table_id", 1))
            self._next_index_id = int(document.get("next_index_id", 1))

    def _persist(self) -> None:
        atomic_write_json(
            self._path,
            {
                "format_version": self.FORMAT_VERSION,
                "next_table_id": self._next_table_id,
                "next_index_id": self._next_index_id,
                "tables": [
                    table.to_dict() for table in sorted(self._tables.values(), key=lambda t: t.id)
                ],
            },
        )

    def tables(self) -> list[TableSchema]:
        with self._lock:
            return list(sorted(self._tables.values(), key=lambda table: table.id))

    def table(self, name: str) -> TableSchema:
        with self._lock:
            try:
                return self._tables[name.lower()]
            except KeyError as error:
                raise CatalogError(f"table {name} does not exist") from error

    def table_by_id(self, table_id: int) -> TableSchema:
        with self._lock:
            for table in self._tables.values():
                if table.id == table_id:
                    return table
        raise CatalogError(f"table id {table_id} does not exist")

    def create_table(self, name: str, columns: Iterable[ColumnSchema]) -> TableSchema:
        with self._lock:
            normalized = name.lower()
            if normalized in self._tables:
                raise CatalogError(f"table {name} already exists")
            column_list = list(columns)
            if not column_list:
                raise CatalogError("a table needs at least one column")
            lowered = [column.name.lower() for column in column_list]
            if len(set(lowered)) != len(lowered):
                raise CatalogError("column names must be unique")
            primary_keys = [column for column in column_list if column.primary_key]
            if len(primary_keys) != 1:
                raise CatalogError("a table needs exactly one primary key")
            if primary_keys[0].data_type not in {DataType.INTEGER, DataType.TEXT}:
                raise CatalogError("the primary key must be INTEGER or TEXT")
            canonical = [
                ColumnSchema(
                    name=column.name.lower(),
                    data_type=column.data_type,
                    nullable=False if column.primary_key else column.nullable,
                    primary_key=column.primary_key,
                )
                for column in column_list
            ]
            table = TableSchema(id=self._next_table_id, name=normalized, columns=canonical)
            self._next_table_id += 1
            self._tables[normalized] = table
            self._persist()
            return table

    def create_index(
        self,
        name: str,
        table_name: str,
        column_name: str,
        unique: bool = False,
    ) -> IndexSchema:
        with self._lock:
            normalized = name.lower()
            for table in self._tables.values():
                if any(index.name.lower() == normalized for index in table.indexes):
                    raise CatalogError(f"index {name} already exists")
            table = self.table(table_name)
            column = table.column(column_name)
            index = IndexSchema(
                id=self._next_index_id,
                name=normalized,
                table_id=table.id,
                column=column.name,
                unique=unique,
            )
            self._next_index_id += 1
            table.indexes.append(index)
            self._persist()
            return index

    def update_stats(self, table_name: str, stats: TableStats) -> None:
        with self._lock:
            self.table(table_name).stats = stats
            self._persist()
