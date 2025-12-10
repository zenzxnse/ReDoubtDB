"""LSM memtable, immutable SSTables, Bloom filters, and tiered compaction."""

from __future__ import annotations

import base64
import bisect
import hashlib
import heapq
import math
import os
import struct
import tempfile
import threading
import zlib
from collections.abc import Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from redoubtdb.errors import CorruptionError, StorageError
from redoubtdb.util import atomic_write_json, fsync_directory, read_json

SST_MAGIC = b"RDSST01\x00"
SST_HEADER = struct.Struct(">8sQ")
SST_ENTRY = struct.Struct(">IiI")
SPARSE_INTERVAL = 128


class BloomFilter:
    """Compact double-hashed Bloom filter."""

    def __init__(self, bit_count: int, hash_count: int, bits: bytes | None = None) -> None:
        self.bit_count = max(64, bit_count)
        self.hash_count = max(1, hash_count)
        byte_count = (self.bit_count + 7) // 8
        self.bits = bytearray(bits if bits is not None else bytes(byte_count))
        if len(self.bits) != byte_count:
            raise CorruptionError("Bloom filter size does not match metadata")

    @classmethod
    def for_capacity(cls, capacity: int, bits_per_key: int = 10) -> BloomFilter:
        bit_count = max(64, capacity * bits_per_key)
        hash_count = max(1, round(bits_per_key * math.log(2)))
        return cls(bit_count, hash_count)

    def _positions(self, key: bytes) -> Iterator[int]:
        digest = hashlib.blake2b(key, digest_size=16).digest()
        first = int.from_bytes(digest[:8], "big")
        second = int.from_bytes(digest[8:], "big") | 1
        for number in range(self.hash_count):
            yield (first + number * second) % self.bit_count

    def add(self, key: bytes) -> None:
        for position in self._positions(key):
            self.bits[position // 8] |= 1 << (position % 8)

    def __contains__(self, key: bytes) -> bool:
        return all(
            self.bits[position // 8] & (1 << (position % 8))
            for position in self._positions(key)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bit_count": self.bit_count,
            "hash_count": self.hash_count,
            "bits": base64.b64encode(self.bits).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> BloomFilter:
        try:
            bits = base64.b64decode(str(value["bits"]), validate=True)
            return cls(int(value["bit_count"]), int(value["hash_count"]), bits)
        except (KeyError, TypeError, ValueError) as error:
            raise CorruptionError("invalid Bloom filter metadata") from error


@dataclass(frozen=True, slots=True)
class SSTableDescriptor:
    generation: int
    level: int
    file_name: str
    count: int
    minimum: bytes
    maximum: bytes
    bloom: BloomFilter

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "level": self.level,
            "file_name": self.file_name,
            "count": self.count,
            "minimum": base64.b64encode(self.minimum).decode("ascii"),
            "maximum": base64.b64encode(self.maximum).decode("ascii"),
            "bloom": self.bloom.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SSTableDescriptor:
        try:
            return cls(
                generation=int(value["generation"]),
                level=int(value["level"]),
                file_name=str(value["file_name"]),
                count=int(value["count"]),
                minimum=base64.b64decode(str(value["minimum"]), validate=True),
                maximum=base64.b64decode(str(value["maximum"]), validate=True),
                bloom=BloomFilter.from_dict(dict(value["bloom"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CorruptionError("invalid SSTable descriptor") from error


class SSTable:
    """Immutable sorted records with a sparse in-memory key directory."""

    def __init__(self, path: Path, descriptor: SSTableDescriptor) -> None:
        self.path = path
        self.descriptor = descriptor
        self._stream = path.open("rb")
        self._lock = threading.RLock()
        self._sparse_keys: list[bytes] = []
        self._sparse_offsets: list[int] = []
        self._verify_and_index()

    @staticmethod
    def _record_checksum(key: bytes, value: bytes | None) -> int:
        marker = b"\x00" if value is None else b"\x01" + value
        return zlib.crc32(key + marker) & 0xFFFFFFFF

    @classmethod
    def write(
        cls,
        directory: Path,
        generation: int,
        level: int,
        entries: Iterable[tuple[bytes, bytes | None]],
    ) -> SSTableDescriptor:
        ordered = list(entries)
        if not ordered:
            raise StorageError("cannot create an empty SSTable")
        if any(ordered[index - 1][0] >= ordered[index][0] for index in range(1, len(ordered))):
            raise StorageError("SSTable input must have strictly increasing keys")
        bloom = BloomFilter.for_capacity(len(ordered))
        for key, _ in ordered:
            bloom.add(key)
        file_name = f"sst-{generation:020d}-l{level}.sst"
        final_path = directory / file_name
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{file_name}.", dir=directory)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(SST_HEADER.pack(SST_MAGIC, len(ordered)))
                for key, value in ordered:
                    value_length = -1 if value is None else len(value)
                    checksum = cls._record_checksum(key, value)
                    stream.write(SST_ENTRY.pack(len(key), value_length, checksum))
                    stream.write(key)
                    if value is not None:
                        stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, final_path)
            fsync_directory(directory)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return SSTableDescriptor(
            generation=generation,
            level=level,
            file_name=file_name,
            count=len(ordered),
            minimum=ordered[0][0],
            maximum=ordered[-1][0],
            bloom=bloom,
        )

    def _read_record(self) -> tuple[bytes, bytes | None] | None:
        header = self._stream.read(SST_ENTRY.size)
        if not header:
            return None
        if len(header) != SST_ENTRY.size:
            raise CorruptionError(f"truncated SSTable entry in {self.path.name}")
        key_length, value_length, expected_checksum = SST_ENTRY.unpack(header)
        if key_length == 0 or value_length < -1:
            raise CorruptionError(f"invalid SSTable entry length in {self.path.name}")
        key = self._stream.read(key_length)
        if len(key) != key_length:
            raise CorruptionError(f"truncated SSTable key in {self.path.name}")
        value = None if value_length == -1 else self._stream.read(value_length)
        if value is not None and len(value) != value_length:
            raise CorruptionError(f"truncated SSTable value in {self.path.name}")
        if self._record_checksum(key, value) != expected_checksum:
            raise CorruptionError(f"SSTable checksum mismatch in {self.path.name}")
        return key, value

    def _verify_and_index(self) -> None:
        with self._lock:
            self._stream.seek(0)
            header = self._stream.read(SST_HEADER.size)
            if len(header) != SST_HEADER.size:
                raise CorruptionError(f"short SSTable header in {self.path.name}")
            magic, count = SST_HEADER.unpack(header)
            if magic != SST_MAGIC:
                raise CorruptionError(f"invalid SSTable magic in {self.path.name}")
            if count != self.descriptor.count:
                raise CorruptionError(f"SSTable count mismatch in {self.path.name}")
            previous: bytes | None = None
            first: bytes | None = None
            last: bytes | None = None
            for index in range(count):
                offset = self._stream.tell()
                record = self._read_record()
                if record is None:
                    raise CorruptionError(f"missing SSTable records in {self.path.name}")
                key, _ = record
                if previous is not None and key <= previous:
                    raise CorruptionError(f"unsorted SSTable {self.path.name}")
                if index % SPARSE_INTERVAL == 0:
                    self._sparse_keys.append(key)
                    self._sparse_offsets.append(offset)
                first = key if first is None else first
                last = key
                previous = key
            if self._stream.read(1):
                raise CorruptionError(f"trailing bytes in SSTable {self.path.name}")
            if first != self.descriptor.minimum or last != self.descriptor.maximum:
                raise CorruptionError(f"SSTable bounds mismatch in {self.path.name}")

    def _offset_for(self, start: bytes | None) -> int:
        if start is None or not self._sparse_keys:
            return SST_HEADER.size
        position = bisect.bisect_right(self._sparse_keys, start) - 1
        return self._sparse_offsets[max(0, position)]

    def iter_range(
        self,
        start: bytes | None = None,
        end: bytes | None = None,
    ) -> Iterator[tuple[bytes, bytes | None]]:
        with self._lock:
            self._stream.seek(self._offset_for(start))
            while True:
                record = self._read_record()
                if record is None:
                    return
                key, value = record
                if start is not None and key < start:
                    continue
                if end is not None and key >= end:
                    return
                yield key, value

    def get_entry(self, key: bytes) -> tuple[bool, bytes | None]:
        if key < self.descriptor.minimum or key > self.descriptor.maximum:
            return False, None
        if key not in self.descriptor.bloom:
            return False, None
        for candidate, value in self.iter_range(key):
            if candidate == key:
                return True, value
            if candidate > key:
                break
        return False, None

    def close(self) -> None:
        with self._lock:
            self._stream.close()


class LSMTree:
    """Ordered byte map with a mutable memtable and immutable generations."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        directory: Path,
        memtable_limit_bytes: int = 4 * 1024 * 1024,
        level0_compaction_trigger: int = 4,
    ) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest_path = directory / "MANIFEST.json"
        self.memtable_limit_bytes = max(1024, memtable_limit_bytes)
        self.level0_compaction_trigger = max(2, level0_compaction_trigger)
        self._lock = threading.RLock()
        self._memtable: dict[bytes, bytes | None] = {}
        self._memtable_bytes = 0
        document = read_json(self.manifest_path)
        if document is None:
            self._next_generation = 1
            self._tables: list[SSTable] = []
            self._persist_manifest()
        else:
            if document.get("format_version") != self.FORMAT_VERSION:
                raise CorruptionError("unsupported LSM manifest format")
            descriptors = [
                SSTableDescriptor.from_dict(item) for item in document.get("tables", [])
            ]
            self._next_generation = int(document.get("next_generation", 1))
            self._tables = [
                SSTable(self.directory / descriptor.file_name, descriptor)
                for descriptor in descriptors
            ]

    def _persist_manifest(self) -> None:
        atomic_write_json(
            self.manifest_path,
            {
                "format_version": self.FORMAT_VERSION,
                "next_generation": self._next_generation,
                "tables": [
                    table.descriptor.to_dict()
                    for table in sorted(
                        self._tables,
                        key=lambda item: item.descriptor.generation,
                    )
                ],
            },
        )

    def put(self, key: bytes, value: bytes | None) -> None:
        if not key:
            raise StorageError("LSM keys cannot be empty")
        with self._lock:
            old = self._memtable.get(key)
            if key in self._memtable:
                self._memtable_bytes -= len(key) + (0 if old is None else len(old))
            self._memtable[key] = value
            self._memtable_bytes += len(key) + (0 if value is None else len(value))
            if self._memtable_bytes >= self.memtable_limit_bytes:
                self.flush()

    def get_entry(self, key: bytes) -> tuple[bool, bytes | None]:
        with self._lock:
            if key in self._memtable:
                return True, self._memtable[key]
            for table in sorted(
                self._tables,
                key=lambda item: item.descriptor.generation,
                reverse=True,
            ):
                found, value = table.get_entry(key)
                if found:
                    return True, value
            return False, None

    def get(self, key: bytes) -> bytes | None:
        found, value = self.get_entry(key)
        return value if found else None

    def iter_range(
        self,
        start: bytes | None = None,
        end: bytes | None = None,
    ) -> Iterator[tuple[bytes, bytes]]:
        with self._lock:
            memory_entries = sorted(
                (key, value)
                for key, value in self._memtable.items()
                if (start is None or key >= start) and (end is None or key < end)
            )
            sources: list[tuple[int, Iterator[tuple[bytes, bytes | None]]]] = [
                (2**63 - 1, iter(memory_entries))
            ]
            sources.extend(
                (table.descriptor.generation, table.iter_range(start, end))
                for table in self._tables
            )
            heap: list[tuple[bytes, int, bytes | None]] = []
            iterators: dict[int, Iterator[tuple[bytes, bytes | None]]] = {}
            priorities: dict[int, int] = {}
            for source_id, (priority, iterator) in enumerate(sources):
                iterators[source_id] = iterator
                priorities[source_id] = priority
                try:
                    key, value = next(iterator)
                except StopIteration:
                    continue
                heapq.heappush(heap, (key, source_id, value))
            while heap:
                key = heap[0][0]
                versions: list[tuple[int, int, bytes | None]] = []
                while heap and heap[0][0] == key:
                    _, source_id, value = heapq.heappop(heap)
                    versions.append((priorities[source_id], source_id, value))
                    try:
                        next_key, next_value = next(iterators[source_id])
                    except StopIteration:
                        continue
                    heapq.heappush(heap, (next_key, source_id, next_value))
                _, _, selected = max(versions, key=lambda item: item[0])
                if selected is not None:
                    yield key, selected

    def flush(self) -> None:
        with self._lock:
            if not self._memtable:
                return
            generation = self._next_generation
            self._next_generation += 1
            descriptor = SSTable.write(
                self.directory,
                generation,
                0,
                sorted(self._memtable.items()),
            )
            table = SSTable(self.directory / descriptor.file_name, descriptor)
            self._tables.append(table)
            self._persist_manifest()
            self._memtable.clear()
            self._memtable_bytes = 0
            level_zero_count = sum(
                table.descriptor.level == 0 for table in self._tables
            )
            if level_zero_count >= self.level0_compaction_trigger:
                self.compact()

    @staticmethod
    def _merge_tables(tables: list[SSTable]) -> Iterator[tuple[bytes, bytes | None]]:
        sources = [table.iter_range() for table in tables]
        priorities = [table.descriptor.generation for table in tables]
        heap: list[tuple[bytes, int, bytes | None]] = []
        for source_id, iterator in enumerate(sources):
            try:
                key, value = next(iterator)
            except StopIteration:
                continue
            heapq.heappush(heap, (key, source_id, value))
        while heap:
            key = heap[0][0]
            versions: list[tuple[int, bytes | None]] = []
            while heap and heap[0][0] == key:
                _, source_id, value = heapq.heappop(heap)
                versions.append((priorities[source_id], value))
                try:
                    next_key, next_value = next(sources[source_id])
                except StopIteration:
                    continue
                heapq.heappush(heap, (next_key, source_id, next_value))
            yield key, max(versions, key=lambda item: item[0])[1]

    def compact(self) -> None:
        with self._lock:
            if len(self._tables) < 2:
                return
            selected = list(self._tables)
            merged = list(self._merge_tables(selected))
            generation = self._next_generation
            self._next_generation += 1
            descriptor = SSTable.write(
                self.directory,
                generation,
                max(table.descriptor.level for table in selected) + 1,
                merged,
            )
            replacement = SSTable(self.directory / descriptor.file_name, descriptor)
            self._tables = [replacement]
            self._persist_manifest()
            for table in selected:
                table.close()
                with suppress(FileNotFoundError):
                    table.path.unlink()
            fsync_directory(self.directory)

    def metrics(self) -> dict[str, int]:
        with self._lock:
            return {
                "memtable_entries": len(self._memtable),
                "memtable_bytes": self._memtable_bytes,
                "sstables": len(self._tables),
                "sstable_entries": sum(table.descriptor.count for table in self._tables),
            }

    def close(self) -> None:
        with self._lock:
            self.flush()
            for table in self._tables:
                table.close()

    def __enter__(self) -> LSMTree:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
