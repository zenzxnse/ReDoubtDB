from __future__ import annotations

import unittest

from redoubtdb.benchmark_compare import compare_results


class BenchmarkComparisonTests(unittest.TestCase):
    def test_change_direction_accounts_for_latency_and_throughput(self) -> None:
        baseline = self.result(100.0, 2.0)
        candidate = self.result(110.0, 1.5)
        changes = {item["metric"]: item for item in compare_results(baseline, candidate)}
        self.assertEqual(changes["insert rows/s"]["improvement_percent"], 10.0)
        self.assertEqual(changes["lookup p50 ms"]["improvement_percent"], 25.0)

    @staticmethod
    def result(throughput: float, latency: float) -> dict[str, object]:
        return {
            "sequential_insert": {"rows_per_second": throughput},
            "secondary_index_lookup": {
                "p50_ms": latency,
                "p95_ms": latency,
                "p99_ms": latency,
            },
            "checkpoint": {"seconds": latency},
            "crash_recovery": {"wal_mib_per_second": throughput},
        }


if __name__ == "__main__":
    unittest.main()
