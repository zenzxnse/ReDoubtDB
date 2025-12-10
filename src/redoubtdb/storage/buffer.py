"""Pinned LRU buffer pool for page files."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from redoubtdb.errors import StorageError
from redoubtdb.storage.page import Page, PageManager, PageType


@dataclass(slots=True)
class BufferFrame:
    page: Page
    pin_count: int = 0
    dirty: bool = False


class BufferPool:
    """Cache pages, pin active users, and flush dirty victims."""

    def __init__(self, manager: PageManager, capacity: int = 64) -> None:
        if capacity < 2:
            raise ValueError("buffer pool capacity must be at least two pages")
        self.manager = manager
        self.capacity = capacity
        self._frames: OrderedDict[int, BufferFrame] = OrderedDict()
        self._lock = threading.RLock()

    def _evict_if_needed(self) -> None:
        if len(self._frames) < self.capacity:
            return
        for page_id, frame in list(self._frames.items()):
            if frame.pin_count == 0:
                if frame.dirty:
                    self.manager.write_page(frame.page)
                del self._frames[page_id]
                return
        raise StorageError("buffer pool is full and every frame is pinned")

    def _load(self, page_id: int) -> BufferFrame:
        frame = self._frames.get(page_id)
        if frame is None:
            self._evict_if_needed()
            frame = BufferFrame(self.manager.read_page(page_id))
            self._frames[page_id] = frame
        self._frames.move_to_end(page_id)
        return frame

    @contextmanager
    def pin(self, page_id: int) -> Iterator[Page]:
        with self._lock:
            frame = self._load(page_id)
            frame.pin_count += 1
        try:
            yield frame.page
        finally:
            with self._lock:
                frame.pin_count -= 1
                if frame.pin_count < 0:
                    raise StorageError(f"negative pin count for page {page_id}")
                self._frames.move_to_end(page_id)

    def new_page(self, page_type: PageType, payload: bytes = b"") -> Page:
        with self._lock:
            self._evict_if_needed()
            page = self.manager.allocate_page(page_type, payload)
            self._frames[page.page_id] = BufferFrame(page)
            self._frames.move_to_end(page.page_id)
            return page

    def mark_dirty(self, page_id: int) -> None:
        with self._lock:
            try:
                self._frames[page_id].dirty = True
            except KeyError as error:
                raise StorageError(f"page {page_id} is not in the buffer pool") from error

    def flush_page(self, page_id: int) -> None:
        with self._lock:
            frame = self._frames.get(page_id)
            if frame is not None and frame.dirty:
                self.manager.write_page(frame.page)
                frame.dirty = False

    def flush_all(self) -> None:
        with self._lock:
            for frame in self._frames.values():
                if frame.dirty:
                    self.manager.write_page(frame.page)
                    frame.dirty = False

    def close(self) -> None:
        self.flush_all()
        self.manager.close()
