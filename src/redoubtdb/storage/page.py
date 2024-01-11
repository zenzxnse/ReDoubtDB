"""Fixed-size checksummed pages with a single-page double-write journal."""

from __future__ import annotations

import json
import os
import struct
import threading
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from redoubtdb.errors import CorruptionError, StorageError
from redoubtdb.util import fsync_directory, stable_json_bytes


PAGE_SIZE = 4096
PAGE_MAGIC = b"RDPG"
PAGE_HEADER = struct.Struct(">4sQBII")
PAGE_PAYLOAD_SIZE = PAGE_SIZE - PAGE_HEADER.size


class PageType(IntEnum):
    SUPERBLOCK = 1
    BPLUS_LEAF = 2
    BPLUS_INTERNAL = 3


@dataclass(slots=True)
class Page:
    page_id: int
    page_type: PageType
    payload: bytes


class PageManager:
    """Own a page file and recover interrupted page replacement."""

    FORMAT_VERSION = 1

    def __init__(self, path: Path) -> None:
        self.path = path
        self.journal_path = path.with_suffix(path.suffix + ".journal")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        created = not self.path.exists()
        self._stream = self.path.open("w+b" if created else "r+b")
        if created:
            self._page_count = 1
            self._root_page = 0
            self._write_frame_direct(self._superblock_page())
            self._stream.flush()
            os.fsync(self._stream.fileno())
            fsync_directory(self.path.parent)
        else:
            self._recover_journal()
            superblock = self._read_page_unlocked(0)
            if superblock.page_type is not PageType.SUPERBLOCK:
                raise CorruptionError("page file has no valid superblock")
            try:
                document = json.loads(superblock.payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise CorruptionError("invalid page superblock") from error
            if document.get("format_version") != self.FORMAT_VERSION:
                raise CorruptionError("unsupported page format")
            if document.get("page_size") != PAGE_SIZE:
                raise CorruptionError("page size does not match this build")
            self._page_count = int(document["page_count"])
            self._root_page = int(document["root_page"])
            expected_size = self._page_count * PAGE_SIZE
            self._stream.seek(0, os.SEEK_END)
            if self._stream.tell() < expected_size:
                raise CorruptionError("page file is shorter than its superblock")

    @property
    def page_count(self) -> int:
        return self._page_count

    @property
    def root_page(self) -> int:
        return self._root_page

    def _superblock_page(self) -> Page:
        payload = stable_json_bytes(
            {
                "format_version": self.FORMAT_VERSION,
                "page_size": PAGE_SIZE,
                "page_count": self._page_count,
                "root_page": self._root_page,
            }
        )
        return Page(0, PageType.SUPERBLOCK, payload)

    @staticmethod
    def _encode_frame(page: Page) -> bytes:
        if len(page.payload) > PAGE_PAYLOAD_SIZE:
            raise StorageError(
                f"page {page.page_id} payload exceeds {PAGE_PAYLOAD_SIZE} bytes"
            )
        checksum = zlib.crc32(page.payload) & 0xFFFFFFFF
        header = PAGE_HEADER.pack(
            PAGE_MAGIC,
            page.page_id,
            int(page.page_type),
            len(page.payload),
            checksum,
        )
        return header + page.payload + bytes(PAGE_SIZE - len(header) - len(page.payload))

    @staticmethod
    def _decode_frame(frame: bytes, expected_page_id: int | None = None) -> Page:
        if len(frame) != PAGE_SIZE:
            raise CorruptionError("short page read")
        magic, page_id, raw_type, payload_length, expected_checksum = PAGE_HEADER.unpack_from(
            frame
        )
        if magic != PAGE_MAGIC:
            raise CorruptionError(f"invalid page magic at page {expected_page_id}")
        if expected_page_id is not None and page_id != expected_page_id:
            raise CorruptionError(
                f"page id mismatch: expected {expected_page_id}, found {page_id}"
            )
        if payload_length > PAGE_PAYLOAD_SIZE:
            raise CorruptionError(f"invalid payload length at page {page_id}")
        try:
            page_type = PageType(raw_type)
        except ValueError as error:
            raise CorruptionError(f"invalid page type at page {page_id}") from error
        payload = frame[PAGE_HEADER.size : PAGE_HEADER.size + payload_length]
        actual_checksum = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_checksum != expected_checksum:
            raise CorruptionError(f"checksum mismatch at page {page_id}")
        return Page(page_id, page_type, payload)

    def _write_frame_direct(self, page: Page) -> None:
        frame = self._encode_frame(page)
        self._stream.seek(page.page_id * PAGE_SIZE)
        self._stream.write(frame)

    def _recover_journal(self) -> None:
        if not self.journal_path.exists() or self.journal_path.stat().st_size == 0:
            return
        data = self.journal_path.read_bytes()
        if len(data) != PAGE_SIZE:
            with self.journal_path.open("wb") as journal:
                journal.flush()
                os.fsync(journal.fileno())
            return
        try:
            page = self._decode_frame(data)
        except CorruptionError:
            with self.journal_path.open("wb") as journal:
                journal.flush()
                os.fsync(journal.fileno())
            return
        self._stream.seek(page.page_id * PAGE_SIZE)
        self._stream.write(data)
        self._stream.flush()
        os.fsync(self._stream.fileno())
        with self.journal_path.open("wb") as journal:
            journal.flush()
            os.fsync(journal.fileno())

    def _read_page_unlocked(self, page_id: int) -> Page:
        self._stream.seek(page_id * PAGE_SIZE)
        frame = self._stream.read(PAGE_SIZE)
        return self._decode_frame(frame, page_id)

    def read_page(self, page_id: int) -> Page:
        with self._lock:
            if not 0 <= page_id < self._page_count:
                raise StorageError(f"page {page_id} is outside the file")
            return self._read_page_unlocked(page_id)

    def write_page(self, page: Page) -> None:
        with self._lock:
            if not 0 <= page.page_id < self._page_count:
                raise StorageError(f"page {page.page_id} is outside the file")
            frame = self._encode_frame(page)
            with self.journal_path.open("wb") as journal:
                journal.write(frame)
                journal.flush()
                os.fsync(journal.fileno())
            fsync_directory(self.journal_path.parent)
            self._stream.seek(page.page_id * PAGE_SIZE)
            self._stream.write(frame)
            self._stream.flush()
            os.fsync(self._stream.fileno())
            with self.journal_path.open("wb") as journal:
                journal.flush()
                os.fsync(journal.fileno())

    def allocate_page(self, page_type: PageType, payload: bytes = b"") -> Page:
        with self._lock:
            page = Page(self._page_count, page_type, payload)
            self._page_count += 1
            self.write_page(page)
            self.write_page(self._superblock_page())
            return page

    def set_root_page(self, page_id: int) -> None:
        with self._lock:
            if not 0 < page_id < self._page_count:
                raise StorageError(f"invalid root page {page_id}")
            self._root_page = page_id
            self.write_page(self._superblock_page())

    def close(self) -> None:
        with self._lock:
            if not self._stream.closed:
                self._stream.flush()
                os.fsync(self._stream.fileno())
                self._stream.close()

    def __enter__(self) -> PageManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
