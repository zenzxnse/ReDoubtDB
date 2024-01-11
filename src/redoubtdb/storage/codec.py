"""Order-preserving keys and deterministic row values."""

from __future__ import annotations

import json
import struct
from typing import Any

from redoubtdb.errors import StorageError
from redoubtdb.util import stable_json_bytes


MAX_TIMESTAMP = 2**64 - 1
ROW_TAG = b"R"


def encode_scalar(value: Any) -> bytes:
    """Encode supported SQL scalars while retaining sort order within a type."""

    if value is None:
        return b"\x00"
    if isinstance(value, bool):
        return b"\x10\x01" if value else b"\x10\x00"
    if isinstance(value, int):
        if not -(2**63) <= value < 2**63:
            raise StorageError("integer key is outside signed 64-bit range")
        shifted = value + 2**63
        return b"\x20" + shifted.to_bytes(8, "big")
    if isinstance(value, str):
        raw = value.encode("utf-8")
        escaped = raw.replace(b"\x00", b"\x00\xff")
        return b"\x30" + escaped + b"\x00\x00"
    raise StorageError(f"cannot encode scalar of type {type(value).__name__}")


def decode_scalar(data: bytes) -> Any:
    """Decode one complete scalar encoding."""

    if data == b"\x00":
        return None
    if data in {b"\x10\x00", b"\x10\x01"}:
        return data[-1] == 1
    if len(data) == 9 and data[0] == 0x20:
        return int.from_bytes(data[1:], "big") - 2**63
    if data.startswith(b"\x30") and data.endswith(b"\x00\x00"):
        raw = data[1:-2].replace(b"\x00\xff", b"\x00")
        return raw.decode("utf-8")
    raise StorageError("invalid scalar encoding")


def prefix_successor(prefix: bytes) -> bytes | None:
    """Return the smallest byte string greater than every key with a prefix."""

    value = bytearray(prefix)
    for position in range(len(value) - 1, -1, -1):
        if value[position] != 0xFF:
            value[position] += 1
            return bytes(value[: position + 1])
    return None


def table_prefix(table_id: int) -> bytes:
    return ROW_TAG + struct.pack(">I", table_id)


def row_identity(table_id: int, primary_key: Any) -> bytes:
    encoded = encode_scalar(primary_key)
    return table_prefix(table_id) + struct.pack(">I", len(encoded)) + encoded


def row_version_key(table_id: int, primary_key: Any, commit_timestamp: int) -> bytes:
    if not 0 <= commit_timestamp <= MAX_TIMESTAMP:
        raise StorageError("invalid commit timestamp")
    inverted = MAX_TIMESTAMP - commit_timestamp
    return row_identity(table_id, primary_key) + inverted.to_bytes(8, "big")


def version_timestamp(key: bytes) -> int:
    if len(key) < 8:
        raise StorageError("row version key is too short")
    return MAX_TIMESTAMP - int.from_bytes(key[-8:], "big")


def identity_from_version_key(key: bytes) -> bytes:
    if len(key) < 8:
        raise StorageError("row version key is too short")
    return key[:-8]


def encode_row(row: dict[str, Any] | None) -> bytes:
    return stable_json_bytes({"deleted": row is None, "row": row})


def decode_row(value: bytes) -> dict[str, Any] | None:
    try:
        document = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StorageError("invalid stored row") from error
    if document.get("deleted"):
        return None
    row = document.get("row")
    if not isinstance(row, dict):
        raise StorageError("stored row payload is not an object")
    return row


def index_value_prefix(value: Any) -> bytes:
    return encode_scalar(value)


def index_key(value: Any, primary_key: Any) -> bytes:
    return encode_scalar(value) + encode_scalar(primary_key)


def encode_primary_key_value(value: Any) -> bytes:
    return stable_json_bytes(value)


def decode_primary_key_value(value: bytes) -> Any:
    try:
        return json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise StorageError("invalid primary key index value") from error
