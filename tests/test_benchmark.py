from __future__ import annotations

import unittest

from redoubtdb.benchmark import percentile


class PercentileTests(unittest.TestCase):
    def test_empty_sample_returns_zero(self) -> None:
        self.assertEqual(percentile([], 0.50), 0.0)

    def test_input_order_does_not_affect_result(self) -> None:
        values = [9.0, 1.0, 5.0, 3.0, 7.0]
        self.assertEqual(percentile(values, 0.50), 5.0)
        self.assertEqual(values, [9.0, 1.0, 5.0, 3.0, 7.0])

    def test_quantiles_are_clamped_to_sample_bounds(self) -> None:
        values = [2.0, 4.0, 8.0]
        self.assertEqual(percentile(values, -1.0), 2.0)
        self.assertEqual(percentile(values, 2.0), 8.0)


if __name__ == "__main__":
    unittest.main()
