from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from redoubtdb.errors import CorruptionError
from redoubtdb.storage.bplus import BPlusTree
from redoubtdb.storage.page import PAGE_HEADER, PAGE_SIZE, Page, PageManager, PageType


class PageManagerTests(unittest.TestCase):
    def test_page_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.dat"
            manager = PageManager(path)
            page = manager.allocate_page(PageType.BPLUS_LEAF, b"payload")
            self.assertEqual(manager.read_page(page.page_id).payload, b"payload")
            manager.close()
            reopened = PageManager(path)
            self.assertEqual(reopened.read_page(page.page_id).payload, b"payload")
            reopened.close()

    def test_double_write_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.dat"
            manager = PageManager(path)
            page = manager.allocate_page(PageType.BPLUS_LEAF, b"old")
            frame = manager._encode_frame(Page(page.page_id, PageType.BPLUS_LEAF, b"new"))
            manager.close()
            manager.journal_path.write_bytes(frame)
            reopened = PageManager(path)
            self.assertEqual(reopened.read_page(page.page_id).payload, b"new")
            reopened.close()

    def test_partial_journal_keeps_old_page(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.dat"
            manager = PageManager(path)
            page = manager.allocate_page(PageType.BPLUS_LEAF, b"old")
            manager.close()
            manager.journal_path.write_bytes(b"partial")
            reopened = PageManager(path)
            self.assertEqual(reopened.read_page(page.page_id).payload, b"old")
            reopened.close()

    def test_checksum_detects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.dat"
            manager = PageManager(path)
            page = manager.allocate_page(PageType.BPLUS_LEAF, b"payload")
            manager.close()
            with path.open("r+b") as stream:
                stream.seek(page.page_id * PAGE_SIZE + PAGE_HEADER.size + 1)
                original = stream.read(1)
                stream.seek(page.page_id * PAGE_SIZE + PAGE_HEADER.size + 1)
                stream.write(bytes([original[0] ^ 0xFF]))
                stream.flush()
                os.fsync(stream.fileno())
            reopened = PageManager(path)
            with self.assertRaises(CorruptionError):
                reopened.read_page(page.page_id)
            reopened.close()


class BPlusTreeTests(unittest.TestCase):
    @staticmethod
    def key(number: int) -> bytes:
        return number.to_bytes(8, "big")

    def test_split_lookup_range_and_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.pages"
            tree = BPlusTree(path, buffer_pool_size=6)
            for number in range(2000):
                tree.insert(self.key(number), f"value-{number}".encode())
            self.assertEqual(tree.get(self.key(731)), b"value-731")
            selected = list(tree.range(self.key(100), self.key(120)))
            self.assertEqual(len(selected), 20)
            report = tree.validate()
            self.assertGreater(report["height"], 1)
            tree.close()
            reopened = BPlusTree(path, buffer_pool_size=6)
            self.assertEqual(reopened.get(self.key(1999)), b"value-1999")
            self.assertEqual(reopened.validate()["items"], 2000)
            reopened.close()

    def test_existing_key_is_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tree = BPlusTree(Path(directory) / "index.pages")
            tree.insert(b"key", b"first")
            tree.insert(b"key", b"second")
            self.assertEqual(tree.get(b"key"), b"second")
            self.assertEqual(len(list(tree.items())), 1)
            tree.close()

    def test_empty_tree_and_range_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tree = BPlusTree(Path(directory) / "index.pages")
            self.assertIsNone(tree.get(self.key(1)))
            self.assertEqual(list(tree.items()), [])
            for number in range(10):
                tree.insert(self.key(number), str(number).encode())
            self.assertEqual(
                [key for key, _ in tree.range(self.key(3), self.key(7))],
                [self.key(number) for number in range(3, 7)],
            )
            self.assertEqual(list(tree.range(self.key(7), self.key(3))), [])
            tree.close()


if __name__ == "__main__":
    unittest.main()
