from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from redoubtdb.storage.lsm import BloomFilter, LSMTree
from redoubtdb.storage.wal import WALRecordType, WriteAheadLog


class BloomFilterTests(unittest.TestCase):
    def test_no_false_negatives(self) -> None:
        bloom = BloomFilter.for_capacity(500)
        keys = [f"key-{number}".encode() for number in range(500)]
        for key in keys:
            bloom.add(key)
        self.assertTrue(all(key in bloom for key in keys))


class LSMTreeTests(unittest.TestCase):
    @staticmethod
    def key(number: int) -> bytes:
        return number.to_bytes(4, "big")

    def test_flush_compact_and_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            tree = LSMTree(
                path,
                memtable_limit_bytes=1024,
                level0_compaction_trigger=3,
            )
            for number in range(600):
                tree.put(self.key(number), f"value-{number}".encode())
            tree.flush()
            self.assertEqual(tree.get(self.key(321)), b"value-321")
            self.assertEqual(
                len(list(tree.iter_range(self.key(50), self.key(75)))),
                25,
            )
            tree.close()
            reopened = LSMTree(path, memtable_limit_bytes=1024)
            self.assertEqual(reopened.get(self.key(599)), b"value-599")
            self.assertEqual(len(list(reopened.iter_range())), 600)
            reopened.close()

    def test_newest_generation_wins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tree = LSMTree(Path(directory), memtable_limit_bytes=1024)
            tree.put(b"key", b"old")
            tree.flush()
            tree.put(b"key", b"new")
            self.assertEqual(tree.get(b"key"), b"new")
            self.assertEqual(list(tree.iter_range()), [(b"key", b"new")])
            tree.close()


class WALTests(unittest.TestCase):
    def test_rotation_and_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            wal = WriteAheadLog(path, segment_size=4096)
            for transaction_id in range(100):
                wal.append(
                    WALRecordType.WRITE,
                    transaction_id,
                    {"payload": "x" * 100},
                )
            wal.force()
            last_lsn = wal.last_lsn
            wal.close()
            reopened = WriteAheadLog(path, segment_size=4096)
            records = list(reopened.records())
            self.assertEqual(len(records), 100)
            self.assertEqual(records[-1].lsn, last_lsn)
            self.assertGreater(len(list(path.glob("*.wal"))), 1)
            reopened.close()

    def test_torn_tail_is_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            wal = WriteAheadLog(path)
            wal.append(WALRecordType.BEGIN, 1, {}, force=True)
            wal.close()
            segment = sorted(path.glob("*.wal"))[-1]
            valid_size = segment.stat().st_size
            with segment.open("ab") as stream:
                stream.write(b"torn-tail")
            reopened = WriteAheadLog(path)
            self.assertEqual(len(list(reopened.records())), 1)
            self.assertEqual(segment.stat().st_size, valid_size)
            reopened.close()


if __name__ == "__main__":
    unittest.main()
