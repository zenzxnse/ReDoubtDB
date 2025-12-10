from __future__ import annotations

import unittest

from redoubtdb.benchmark import percentile, validate_configuration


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


class ConfigurationTests(unittest.TestCase):
    def test_positive_configuration_is_valid(self) -> None:
        validate_configuration(100, 10, 25)

    def test_non_positive_values_are_rejected(self) -> None:
        for configuration in [(0, 10, 5), (10, 0, 5), (10, 5, 0), (-1, 5, 5)]:
            with (
                self.subTest(configuration=configuration),
                self.assertRaisesRegex(ValueError, "must be positive"),
            ):
                validate_configuration(*configuration)

    def test_negative_warmup_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "warmup lookups"):
            validate_configuration(100, 10, 25, -1)


if __name__ == "__main__":
    unittest.main()
