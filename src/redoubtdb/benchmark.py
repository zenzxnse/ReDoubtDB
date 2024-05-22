"""Reproducible embedded write, lookup, checkpoint, and recovery benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from redoubtdb.database import Database
from redoubtdb.util import atomic_write_json


def validate_configuration(
    row_count: int,
    lookup_count: int,
    batch_size: int,
    warmup_lookups: int = 0,
) -> None:
    if row_count <= 0 or lookup_count <= 0 or batch_size <= 0:
        raise ValueError("rows, lookups, and batch size must be positive")
    if warmup_lookups < 0:
        raise ValueError("warmup lookups must not be negative")


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * quantile))))
    return ordered[position]


def _insert_rows(database: Database, row_count: int, batch_size: int) -> float:
    started = time.perf_counter_ns()
    with database.session() as session:
        session.execute("BEGIN")
        for batch_start in range(0, row_count, batch_size):
            batch_end = min(row_count, batch_start + batch_size)
            values = ",".join(
                f"({number}, 'user-{number}', {18 + number % 63})"
                for number in range(batch_start, batch_end)
            )
            session.execute(f"INSERT INTO bench_users VALUES {values}")
        session.execute("COMMIT")
    return (time.perf_counter_ns() - started) / 1_000_000_000


def _crash_writer(data_directory: Path, row_count: int) -> None:
    database = Database(data_directory, memtable_limit_bytes=2**60)
    database.execute("CREATE TABLE recovery_rows (id INTEGER PRIMARY KEY, payload TEXT)")
    with database.session() as session:
        session.execute("BEGIN")
        for batch_start in range(0, row_count, 250):
            batch_end = min(row_count, batch_start + 250)
            values = ",".join(
                f"({number}, 'recovery-payload-{number}')"
                for number in range(batch_start, batch_end)
            )
            session.execute(f"INSERT INTO recovery_rows VALUES {values}")
        session.execute("COMMIT")
    os._exit(0)


def _measure_recovery(parent: Path, row_count: int) -> dict[str, Any]:
    recovery_directory = parent / "recovery"
    environment = os.environ.copy()
    command = [
        sys.executable,
        "-m",
        "redoubtdb.benchmark",
        "--crash-writer",
        str(recovery_directory),
        "--rows",
        str(row_count),
    ]
    subprocess.run(command, check=True, env=environment, stdout=subprocess.DEVNULL)
    wal_bytes = sum(path.stat().st_size for path in (recovery_directory / "wal").glob("*.wal"))
    started = time.perf_counter_ns()
    database = Database(recovery_directory, memtable_limit_bytes=2**60)
    recovery_seconds = (time.perf_counter_ns() - started) / 1_000_000_000
    result = database.execute("SELECT count(*) AS recovered FROM recovery_rows")[-1]
    database.close()
    recovered = result.rows[0][0]
    if recovered != row_count:
        raise RuntimeError(
            f"recovery returned {recovered} rows, expected {row_count}"
        )
    return {
        "wal_bytes": wal_bytes,
        "rows": row_count,
        "seconds": recovery_seconds,
        "wal_mib_per_second": (
            wal_bytes / (1024 * 1024) / recovery_seconds if recovery_seconds else 0.0
        ),
    }


def run_benchmark(
    data_directory: Path,
    row_count: int,
    lookup_count: int,
    batch_size: int,
    seed: int,
    warmup_lookups: int = 100,
) -> dict[str, Any]:
    validate_configuration(row_count, lookup_count, batch_size, warmup_lookups)
    random_generator = random.Random(seed)
    main_directory = data_directory / "main"
    database = Database(main_directory)
    database.execute(
        "CREATE TABLE bench_users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER)"
    )
    insert_seconds = _insert_rows(database, row_count, batch_size)
    database.execute("CREATE INDEX age_idx ON bench_users(age)")
    database.execute("CREATE UNIQUE INDEX name_idx ON bench_users(name)")
    database.execute("ANALYZE bench_users")
    warmup_keys = [random_generator.randrange(row_count) for _ in range(warmup_lookups)]
    with database.session() as session:
        for key in warmup_keys:
            session.execute(
                "SELECT age FROM bench_users WHERE name = ?",
                [f"user-{key}"],
            )
    keys = [random_generator.randrange(row_count) for _ in range(lookup_count)]
    latencies_ms: list[float] = []
    with database.session() as session:
        for key in keys:
            started = time.perf_counter_ns()
            result = session.execute(
                "SELECT age FROM bench_users WHERE name = ?",
                [f"user-{key}"],
            )[-1]
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            if result.row_count != 1:
                raise RuntimeError(f"indexed lookup missed key {key}")
            latencies_ms.append(elapsed_ms)
    checkpoint_started = time.perf_counter_ns()
    checkpoint = database.storage.checkpoint()
    checkpoint_seconds = (time.perf_counter_ns() - checkpoint_started) / 1_000_000_000
    database.close()
    recovery_rows = min(row_count, max(1000, row_count // 4))
    recovery = _measure_recovery(data_directory, recovery_rows)
    return {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "seed": seed,
        },
        "configuration": {
            "rows": row_count,
            "lookups": lookup_count,
            "warmup_lookups": warmup_lookups,
            "insert_batch_size": batch_size,
        },
        "sequential_insert": {
            "seconds": insert_seconds,
            "rows_per_second": row_count / insert_seconds if insert_seconds else 0.0,
        },
        "secondary_index_lookup": {
            "samples": lookup_count,
            "p50_ms": percentile(latencies_ms, 0.50),
            "p95_ms": percentile(latencies_ms, 0.95),
            "p99_ms": percentile(latencies_ms, 0.99),
            "maximum_ms": max(latencies_ms, default=0.0),
        },
        "checkpoint": {
            "seconds": checkpoint_seconds,
            **checkpoint,
        },
        "crash_recovery": recovery,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="redoubtdb-bench")
    parser.add_argument("--rows", type=int, default=10000)
    parser.add_argument("--lookups", type=int, default=1000)
    parser.add_argument("--warmup-lookups", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=250)
    parser.add_argument("--seed", type=int, default=7432)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--keep-data", action="store_true")
    parser.add_argument("--crash-writer", type=Path)
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    try:
        validate_configuration(
            arguments.rows,
            arguments.lookups,
            arguments.batch_size,
            arguments.warmup_lookups,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if arguments.crash_writer is not None:
        _crash_writer(arguments.crash_writer, arguments.rows)
    temporary: Path | None = None
    if arguments.data_dir is None:
        temporary = Path(tempfile.mkdtemp(prefix="redoubtdb-benchmark-"))
        data_directory = temporary
    else:
        data_directory = arguments.data_dir
        if data_directory.exists() and any(data_directory.iterdir()):
            raise SystemExit(f"benchmark data directory is not empty: {data_directory}")
        data_directory.mkdir(parents=True, exist_ok=True)
    try:
        result = run_benchmark(
            data_directory,
            arguments.rows,
            arguments.lookups,
            arguments.batch_size,
            arguments.seed,
            arguments.warmup_lookups,
        )
        if arguments.output is not None:
            atomic_write_json(arguments.output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        if temporary is not None and not arguments.keep_data:
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
