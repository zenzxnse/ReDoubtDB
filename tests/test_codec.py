from __future__ import annotations

import unittest

from redoubtdb.errors import StorageError
from redoubtdb.storage.codec import (
    decode_row,
    decode_scalar,
    encode_row,
    encode_scalar,
    prefix_successor,
    row_version_key,
)


class StorageCodecTests(unittest.TestCase):
    def test_scalar_round_trip_and_integer_order(self) -> None:
        values = [None, False, True, -(2**63), -1, 0, 1, 2**63 - 1, "", "a\0b", "λ"]
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(decode_scalar(encode_scalar(value)), value)
        integers = [-100, -1, 0, 1, 100]
        self.assertEqual(sorted(integers, key=encode_scalar), integers)

    def test_newer_versions_sort_before_older_versions(self) -> None:
        keys = [row_version_key(1, 7, timestamp) for timestamp in [1, 2, 3]]
        self.assertEqual(sorted(keys), list(reversed(keys)))

    def test_prefix_successor_handles_carry_and_maximum(self) -> None:
        self.assertEqual(prefix_successor(b"abc\xff"), b"abd")
        self.assertIsNone(prefix_successor(b"\xff\xff"))

    def test_rows_distinguish_tombstones_from_empty_objects(self) -> None:
        self.assertIsNone(decode_row(encode_row(None)))
        self.assertEqual(decode_row(encode_row({})), {})

    def test_out_of_range_integer_is_rejected(self) -> None:
        with self.assertRaisesRegex(StorageError, "signed 64-bit"):
            encode_scalar(2**63)


if __name__ == "__main__":
    unittest.main()
