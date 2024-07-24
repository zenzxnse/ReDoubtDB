"""Compare two RedoubtDB benchmark result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

METRICS = {
    "insert rows/s": ("sequential_insert", "rows_per_second", True),
    "lookup p50 ms": ("secondary_index_lookup", "p50_ms", False),
    "lookup p95 ms": ("secondary_index_lookup", "p95_ms", False),
    "lookup p99 ms": ("secondary_index_lookup", "p99_ms", False),
    "checkpoint seconds": ("checkpoint", "seconds", False),
    "recovery MiB/s": ("crash_recovery", "wal_mib_per_second", True),
}


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> list[dict[str, float | str]]:
    comparisons: list[dict[str, float | str]] = []
    for name, (section, field, higher_is_better) in METRICS.items():
        old = float(baseline[section][field])
        new = float(candidate[section][field])
        change = ((new - old) / old * 100.0) if old else 0.0
        improvement = change if higher_is_better else -change
        comparisons.append(
            {
                "metric": name,
                "baseline": old,
                "candidate": new,
                "change_percent": change,
                "improvement_percent": improvement,
            }
        )
    return comparisons


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="redoubtdb-bench-compare")
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--fail-on-regression", type=float, metavar="PERCENT")
    parser.add_argument("--json", action="store_true")
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    baseline = json.loads(arguments.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(arguments.candidate.read_text(encoding="utf-8"))
    comparisons = compare_results(baseline, candidate)
    if arguments.json:
        print(json.dumps(comparisons, indent=2))
    else:
        print(f"{'metric':24} {'baseline':>12} {'candidate':>12} {'change':>10}")
        for item in comparisons:
            print(
                f"{item['metric']:24} {item['baseline']:12.3f} "
                f"{item['candidate']:12.3f} {item['change_percent']:+9.2f}%"
            )
    threshold = arguments.fail_on_regression
    if threshold is not None and any(
        float(item["improvement_percent"]) < -threshold for item in comparisons
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
