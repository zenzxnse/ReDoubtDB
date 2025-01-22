from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from redoubtdb.util import atomic_write_bytes, atomic_write_json, read_json, stable_json_bytes


class UtilityTests(unittest.TestCase):
    def test_atomic_write_replaces_existing_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "value.bin"
            atomic_write_bytes(path, b"first")
            atomic_write_bytes(path, b"second")
            self.assertEqual(path.read_bytes(), b"second")
            self.assertEqual(list(path.parent.glob(f".{path.name}.*")), [])

    def test_stable_json_is_canonical_and_unicode_preserving(self) -> None:
        encoded = stable_json_bytes({"z": 1, "a": "λ"})
        self.assertEqual(encoded, '{"a":"λ","z":1}'.encode())
        self.assertEqual(json.loads(encoded), {"a": "λ", "z": 1})

    def test_json_helpers_support_defaults_and_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            sentinel = object()
            self.assertIs(read_json(path, sentinel), sentinel)
            atomic_write_json(path, {"revision": 3})
            self.assertEqual(read_json(path), {"revision": 3})


if __name__ == "__main__":
    unittest.main()
