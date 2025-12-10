"""Persistent byte-key B+ tree over the page and buffer managers."""

from __future__ import annotations

import bisect
import struct
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from redoubtdb.errors import CorruptionError, StorageError
from redoubtdb.storage.buffer import BufferPool
from redoubtdb.storage.page import PAGE_PAYLOAD_SIZE, PageManager, PageType

LEAF_HEADER = struct.Struct(">QH")
LEAF_ENTRY = struct.Struct(">HI")
INTERNAL_HEADER = struct.Struct(">QH")
INTERNAL_ENTRY = struct.Struct(">HQ")


@dataclass(slots=True)
class LeafNode:
    keys: list[bytes]
    values: list[bytes]
    next_leaf: int = 0


@dataclass(slots=True)
class InternalNode:
    keys: list[bytes]
    children: list[int]


Node = LeafNode | InternalNode


def encode_leaf(node: LeafNode) -> bytes:
    if len(node.keys) != len(node.values):
        raise StorageError("leaf key and value counts differ")
    chunks = [LEAF_HEADER.pack(node.next_leaf, len(node.keys))]
    for key, value in zip(node.keys, node.values, strict=True):
        if len(key) > 65535:
            raise StorageError("B+ tree key exceeds 65535 bytes")
        chunks.append(LEAF_ENTRY.pack(len(key), len(value)))
        chunks.extend((key, value))
    payload = b"".join(chunks)
    if len(payload) > PAGE_PAYLOAD_SIZE:
        raise StorageError("leaf node does not fit in one page")
    return payload


def decode_leaf(payload: bytes) -> LeafNode:
    if len(payload) < LEAF_HEADER.size:
        raise CorruptionError("short B+ tree leaf")
    next_leaf, count = LEAF_HEADER.unpack_from(payload)
    position = LEAF_HEADER.size
    keys: list[bytes] = []
    values: list[bytes] = []
    for _ in range(count):
        if position + LEAF_ENTRY.size > len(payload):
            raise CorruptionError("truncated B+ tree leaf entry")
        key_length, value_length = LEAF_ENTRY.unpack_from(payload, position)
        position += LEAF_ENTRY.size
        end = position + key_length + value_length
        if end > len(payload):
            raise CorruptionError("truncated B+ tree leaf value")
        keys.append(payload[position : position + key_length])
        position += key_length
        values.append(payload[position : position + value_length])
        position += value_length
    if position != len(payload):
        raise CorruptionError("trailing bytes in B+ tree leaf")
    if keys != sorted(keys):
        raise CorruptionError("unsorted B+ tree leaf")
    return LeafNode(keys, values, next_leaf)


def encode_internal(node: InternalNode) -> bytes:
    if len(node.children) != len(node.keys) + 1:
        raise StorageError("internal node child count is invalid")
    chunks = [INTERNAL_HEADER.pack(node.children[0], len(node.keys))]
    for key, child in zip(node.keys, node.children[1:], strict=True):
        if len(key) > 65535:
            raise StorageError("B+ tree key exceeds 65535 bytes")
        chunks.extend((INTERNAL_ENTRY.pack(len(key), child), key))
    payload = b"".join(chunks)
    if len(payload) > PAGE_PAYLOAD_SIZE:
        raise StorageError("internal node does not fit in one page")
    return payload


def decode_internal(payload: bytes) -> InternalNode:
    if len(payload) < INTERNAL_HEADER.size:
        raise CorruptionError("short B+ tree internal node")
    first_child, count = INTERNAL_HEADER.unpack_from(payload)
    position = INTERNAL_HEADER.size
    keys: list[bytes] = []
    children = [first_child]
    for _ in range(count):
        if position + INTERNAL_ENTRY.size > len(payload):
            raise CorruptionError("truncated B+ tree internal entry")
        key_length, child = INTERNAL_ENTRY.unpack_from(payload, position)
        position += INTERNAL_ENTRY.size
        end = position + key_length
        if end > len(payload):
            raise CorruptionError("truncated B+ tree internal key")
        keys.append(payload[position:end])
        children.append(child)
        position = end
    if position != len(payload):
        raise CorruptionError("trailing bytes in B+ tree internal node")
    if keys != sorted(keys):
        raise CorruptionError("unsorted B+ tree internal node")
    return InternalNode(keys, children)


class BPlusTree:
    """B+ tree with bytewise ordering and linked leaves."""

    def __init__(self, path: Path, buffer_pool_size: int = 64) -> None:
        self.manager = PageManager(path)
        self.pool = BufferPool(self.manager, buffer_pool_size)
        self._lock = threading.RLock()
        if self.manager.root_page == 0:
            root = self.pool.new_page(PageType.BPLUS_LEAF, encode_leaf(LeafNode([], [])))
            self.manager.set_root_page(root.page_id)

    @property
    def root_page(self) -> int:
        return self.manager.root_page

    def _decode_page(self, page_id: int) -> Node:
        with self.pool.pin(page_id) as page:
            if page.page_type is PageType.BPLUS_LEAF:
                return decode_leaf(page.payload)
            if page.page_type is PageType.BPLUS_INTERNAL:
                return decode_internal(page.payload)
            raise CorruptionError(f"page {page_id} is not a B+ tree node")

    def _store_node(self, page_id: int, node: Node) -> None:
        with self.pool.pin(page_id) as page:
            if isinstance(node, LeafNode):
                if page.page_type is not PageType.BPLUS_LEAF:
                    raise CorruptionError("cannot store leaf in an internal page")
                page.payload = encode_leaf(node)
            else:
                if page.page_type is not PageType.BPLUS_INTERNAL:
                    raise CorruptionError("cannot store internal node in a leaf page")
                page.payload = encode_internal(node)
            self.pool.mark_dirty(page_id)

    @staticmethod
    def _leaf_fits(node: LeafNode) -> bool:
        size = LEAF_HEADER.size
        size += sum(
            LEAF_ENTRY.size + len(key) + len(value)
            for key, value in zip(node.keys, node.values, strict=True)
        )
        return size <= PAGE_PAYLOAD_SIZE

    @staticmethod
    def _internal_fits(node: InternalNode) -> bool:
        size = INTERNAL_HEADER.size
        size += sum(INTERNAL_ENTRY.size + len(key) for key in node.keys)
        return size <= PAGE_PAYLOAD_SIZE

    def insert(self, key: bytes, value: bytes) -> None:
        if not key:
            raise StorageError("B+ tree keys cannot be empty")
        with self._lock:
            split = self._insert_recursive(self.root_page, key, value)
            if split is not None:
                separator, right_page = split
                root = InternalNode([separator], [self.root_page, right_page])
                new_root = self.pool.new_page(PageType.BPLUS_INTERNAL, encode_internal(root))
                self.manager.set_root_page(new_root.page_id)

    def _insert_recursive(self, page_id: int, key: bytes, value: bytes) -> tuple[bytes, int] | None:
        node = self._decode_page(page_id)
        if isinstance(node, LeafNode):
            position = bisect.bisect_left(node.keys, key)
            if position < len(node.keys) and node.keys[position] == key:
                node.values[position] = value
            else:
                node.keys.insert(position, key)
                node.values.insert(position, value)
            if self._leaf_fits(node):
                self._store_node(page_id, node)
                return None
            if len(node.keys) < 2:
                raise StorageError("one B+ tree leaf entry is too large")
            midpoint = len(node.keys) // 2
            right = LeafNode(
                node.keys[midpoint:],
                node.values[midpoint:],
                node.next_leaf,
            )
            right_page = self.pool.new_page(PageType.BPLUS_LEAF, encode_leaf(right))
            left = LeafNode(node.keys[:midpoint], node.values[:midpoint], right_page.page_id)
            self._store_node(page_id, left)
            return right.keys[0], right_page.page_id
        child_position = bisect.bisect_right(node.keys, key)
        split = self._insert_recursive(node.children[child_position], key, value)
        if split is None:
            return None
        separator, right_page = split
        node.keys.insert(child_position, separator)
        node.children.insert(child_position + 1, right_page)
        if self._internal_fits(node):
            self._store_node(page_id, node)
            return None
        midpoint = len(node.keys) // 2
        promoted = node.keys[midpoint]
        right = InternalNode(node.keys[midpoint + 1 :], node.children[midpoint + 1 :])
        right_node_page = self.pool.new_page(
            PageType.BPLUS_INTERNAL,
            encode_internal(right),
        )
        left = InternalNode(node.keys[:midpoint], node.children[: midpoint + 1])
        self._store_node(page_id, left)
        return promoted, right_node_page.page_id

    def get(self, key: bytes) -> bytes | None:
        with self._lock:
            page_id = self.root_page
            while True:
                node = self._decode_page(page_id)
                if isinstance(node, LeafNode):
                    position = bisect.bisect_left(node.keys, key)
                    if position < len(node.keys) and node.keys[position] == key:
                        return node.values[position]
                    return None
                page_id = node.children[bisect.bisect_right(node.keys, key)]

    def _leaf_for_start(self, start: bytes | None) -> tuple[int, LeafNode]:
        page_id = self.root_page
        while True:
            node = self._decode_page(page_id)
            if isinstance(node, LeafNode):
                return page_id, node
            position = 0 if start is None else bisect.bisect_right(node.keys, start)
            page_id = node.children[position]

    def range(
        self,
        start: bytes | None = None,
        end: bytes | None = None,
    ) -> Iterator[tuple[bytes, bytes]]:
        with self._lock:
            _, leaf = self._leaf_for_start(start)
            results: list[tuple[bytes, bytes]] = []
            first = True
            while True:
                position = bisect.bisect_left(leaf.keys, start) if first and start else 0
                first = False
                for key, value in zip(leaf.keys[position:], leaf.values[position:], strict=True):
                    if end is not None and key >= end:
                        return iter(results)
                    results.append((key, value))
                if leaf.next_leaf == 0:
                    return iter(results)
                next_node = self._decode_page(leaf.next_leaf)
                if not isinstance(next_node, LeafNode):
                    raise CorruptionError("leaf chain points to an internal node")
                leaf = next_node

    def items(self) -> Iterator[tuple[bytes, bytes]]:
        return self.range()

    def bulk_insert(self, entries: Iterator[tuple[bytes, bytes]]) -> None:
        for key, value in entries:
            self.insert(key, value)

    def validate(self) -> dict[str, int]:
        with self._lock:
            visited: set[int] = set()
            leaf_depths: set[int] = set()

            def walk(page_id: int, depth: int) -> tuple[bytes | None, bytes | None]:
                if page_id in visited:
                    raise CorruptionError("cycle in B+ tree")
                visited.add(page_id)
                node = self._decode_page(page_id)
                if isinstance(node, LeafNode):
                    leaf_depths.add(depth)
                    if not node.keys:
                        return None, None
                    return node.keys[0], node.keys[-1]
                boundaries = [walk(child, depth + 1) for child in node.children]
                for index, separator in enumerate(node.keys):
                    left_max = boundaries[index][1]
                    right_min = boundaries[index + 1][0]
                    if left_max is not None and left_max >= separator:
                        raise CorruptionError("left child crosses B+ tree separator")
                    if right_min is not None and right_min < separator:
                        raise CorruptionError("right child crosses B+ tree separator")
                return boundaries[0][0], boundaries[-1][1]

            walk(self.root_page, 0)
            if len(leaf_depths) > 1:
                raise CorruptionError("B+ tree leaves are at different depths")
            item_count = sum(1 for _ in self.items())
            return {
                "pages": len(visited),
                "height": next(iter(leaf_depths), 0) + 1,
                "items": item_count,
            }

    def flush(self) -> None:
        with self._lock:
            self.pool.flush_all()

    def close(self) -> None:
        with self._lock:
            self.pool.close()

    def __enter__(self) -> BPlusTree:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
