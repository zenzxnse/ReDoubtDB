"""Segmented write-ahead log with checksummed records and torn-tail repair."""

from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from redoubtdb.errors import CorruptionError, StorageError
from redoubtdb.util import fsync_directory, stable_json_bytes

WAL_HEADER = struct.Struct(">II")
MAX_WAL_RECORD = 16 * 1024 * 1024


class WALRecordType(StrEnum):
    BEGIN = "BEGIN"
    WRITE = "WRITE"
    COMMIT = "COMMIT"
    ABORT = "ABORT"
    CHECKPOINT = "CHECKPOINT"


@dataclass(frozen=True, slots=True)
class WALRecord:
    lsn: int
    record_type: WALRecordType
    transaction_id: int
    payload: dict[str, Any]


class WriteAheadLog:
    """Append logical records and make valid prefixes recoverable."""

    def __init__(self, directory: Path, segment_size: int = 16 * 1024 * 1024) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.segment_size = max(4096, segment_size)
        self._lock = threading.RLock()
        segments = self._segment_paths()
        if not segments:
            self._current_segment = 1
            current_path = self._segment_path(self._current_segment)
            current_path.touch()
            fsync_directory(self.directory)
            segments = [current_path]
        self._repair_and_validate(segments)
        records = list(self.records())
        self._next_lsn = records[-1].lsn + 1 if records else 1
        self._current_segment = int(segments[-1].stem)
        self._stream = segments[-1].open("ab")

    def _segment_path(self, number: int) -> Path:
        return self.directory / f"{number:020d}.wal"

    def _segment_paths(self) -> list[Path]:
        return sorted(self.directory.glob("[0-9]*.wal"))

    @staticmethod
    def _decode_document(data: bytes) -> WALRecord:
        try:
            document = json.loads(data.decode("utf-8"))
            return WALRecord(
                lsn=int(document["lsn"]),
                record_type=WALRecordType(document["type"]),
                transaction_id=int(document["txid"]),
                payload=dict(document.get("payload", {})),
            )
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise CorruptionError("invalid WAL record document") from error

    @classmethod
    def _read_stream(
        cls,
        stream: Any,
    ) -> Iterator[tuple[int, WALRecord]]:
        while True:
            offset = stream.tell()
            header = stream.read(WAL_HEADER.size)
            if not header:
                return
            if len(header) != WAL_HEADER.size:
                raise CorruptionError("torn WAL header")
            length, expected_checksum = WAL_HEADER.unpack(header)
            if length == 0 or length > MAX_WAL_RECORD:
                raise CorruptionError("invalid WAL record length")
            data = stream.read(length)
            if len(data) != length:
                raise CorruptionError("torn WAL payload")
            if zlib.crc32(data) & 0xFFFFFFFF != expected_checksum:
                raise CorruptionError("WAL checksum mismatch")
            yield offset, cls._decode_document(data)

    def _repair_and_validate(self, segments: list[Path]) -> None:
        previous_lsn = 0
        for index, path in enumerate(segments):
            last_segment = index == len(segments) - 1
            valid_end = 0
            try:
                with path.open("rb") as stream:
                    for _, record in self._read_stream(stream):
                        if record.lsn <= previous_lsn:
                            raise CorruptionError("WAL LSNs are not strictly increasing")
                        previous_lsn = record.lsn
                        valid_end = stream.tell()
            except CorruptionError:
                if not last_segment:
                    raise
                with path.open("r+b") as stream:
                    stream.truncate(valid_end)
                    stream.flush()
                    os.fsync(stream.fileno())

    def records(self, start_lsn: int = 0) -> Iterator[WALRecord]:
        previous_lsn = 0
        for path in self._segment_paths():
            with path.open("rb") as stream:
                for _, record in self._read_stream(stream):
                    if record.lsn <= previous_lsn:
                        raise CorruptionError("WAL LSNs are not strictly increasing")
                    previous_lsn = record.lsn
                    if record.lsn > start_lsn:
                        yield record

    @staticmethod
    def _encode_record(
        lsn: int,
        record_type: WALRecordType,
        transaction_id: int,
        payload: dict[str, Any],
    ) -> bytes:
        data = stable_json_bytes(
            {
                "lsn": lsn,
                "type": record_type.value,
                "txid": transaction_id,
                "payload": payload,
            }
        )
        if len(data) > MAX_WAL_RECORD:
            raise StorageError("WAL record exceeds the maximum size")
        checksum = zlib.crc32(data) & 0xFFFFFFFF
        return WAL_HEADER.pack(len(data), checksum) + data

    def _rotate(self) -> None:
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        self._current_segment += 1
        path = self._segment_path(self._current_segment)
        path.touch()
        fsync_directory(self.directory)
        self._stream = path.open("ab")

    def append_batch(
        self,
        entries: Iterable[tuple[WALRecordType, int, dict[str, Any]]],
        force: bool = True,
    ) -> list[int]:
        with self._lock:
            assigned: list[int] = []
            for record_type, transaction_id, payload in entries:
                lsn = self._next_lsn
                frame = self._encode_record(lsn, record_type, transaction_id, payload)
                if self._stream.tell() > 0 and self._stream.tell() + len(frame) > self.segment_size:
                    self._rotate()
                self._stream.write(frame)
                assigned.append(lsn)
                self._next_lsn += 1
            self._stream.flush()
            if force and assigned:
                os.fsync(self._stream.fileno())
            return assigned

    def append(
        self,
        record_type: WALRecordType,
        transaction_id: int,
        payload: dict[str, Any],
        force: bool = False,
    ) -> int:
        return self.append_batch([(record_type, transaction_id, payload)], force)[0]

    @property
    def last_lsn(self) -> int:
        return self._next_lsn - 1

    def force(self) -> None:
        with self._lock:
            self._stream.flush()
            os.fsync(self._stream.fileno())

    def size_bytes(self) -> int:
        return sum(path.stat().st_size for path in self._segment_paths())

    def prune_before(self, replay_lsn: int) -> int:
        with self._lock:
            removed = 0
            paths = self._segment_paths()
            for path in paths[:-1]:
                maximum = 0
                with path.open("rb") as stream:
                    for _, record in self._read_stream(stream):
                        maximum = record.lsn
                if maximum and maximum <= replay_lsn:
                    path.unlink()
                    removed += 1
            if removed:
                fsync_directory(self.directory)
            return removed

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                self.force()
                self._stream.close()

    def __enter__(self) -> WriteAheadLog:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
