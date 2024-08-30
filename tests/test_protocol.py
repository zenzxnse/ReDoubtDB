from __future__ import annotations

import math
import unittest

from redoubtdb.errors import ProtocolError
from redoubtdb.protocol import FRAME_HEADER, decode_payload, encode_frame


class ProtocolCodecTests(unittest.TestCase):
    def test_frame_round_trip_preserves_unicode(self) -> None:
        message = {"sql": "SELECT 'λ'", "parameters": [1, None, True]}
        frame = encode_frame(message)
        (payload_length,) = FRAME_HEADER.unpack(frame[: FRAME_HEADER.size])
        self.assertEqual(payload_length, len(frame) - FRAME_HEADER.size)
        self.assertEqual(decode_payload(frame[FRAME_HEADER.size :]), message)

    def test_non_object_payload_is_rejected(self) -> None:
        with self.assertRaisesRegex(ProtocolError, "JSON object"):
            decode_payload(b"[1,2,3]")

    def test_non_finite_numbers_are_rejected(self) -> None:
        with self.assertRaisesRegex(ProtocolError, "valid JSON"):
            encode_frame({"value": math.nan})

    def test_invalid_utf8_is_rejected(self) -> None:
        with self.assertRaisesRegex(ProtocolError, "invalid JSON"):
            decode_payload(b"\xff")


if __name__ == "__main__":
    unittest.main()
