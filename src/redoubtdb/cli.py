"""Interactive and one-shot command-line client."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from redoubtdb.client import Client, RemoteDatabaseError
from redoubtdb.database import QueryResult


def _format_table(result: QueryResult) -> str:
    if not result.columns:
        return result.message or result.command
    values = [["NULL" if value is None else str(value) for value in row] for row in result.rows]
    widths = [len(column) for column in result.columns]
    for row in values:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    header = " | ".join(
        column.ljust(widths[index]) for index, column in enumerate(result.columns)
    )
    separator = "-+-".join("-" * width for width in widths)
    body = [
        " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))
        for row in values
    ]
    suffix = f"({result.row_count} row{'s' if result.row_count != 1 else ''})"
    return "\n".join([header, separator, *body, suffix])


def _print_results(results: list[QueryResult], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps([result.to_dict() for result in results], ensure_ascii=False, indent=2))
        return
    for index, result in enumerate(results):
        if index:
            print()
        print(_format_table(result))


def _run_interactive(client: Client, as_json: bool = False) -> int:
    buffer: list[str] = []
    show_plan = False
    while True:
        prompt = "redoubt> " if not buffer else "      -> "
        try:
            line = input(prompt)
        except EOFError:
            print()
            return 0
        stripped = line.strip()
        if not buffer and stripped.startswith("\\"):
            command = stripped.lower()
            if command in {"\\q", "\\quit", "\\exit"}:
                return 0
            if command == "\\plan":
                show_plan = not show_plan
                print(f"automatic plans {'on' if show_plan else 'off'}")
                continue
            if command == "\\tables":
                _print_results(client.execute("SHOW TABLES"), as_json)
                continue
            if command == "\\metrics":
                print(json.dumps(client.metrics(), ensure_ascii=False, indent=2))
                continue
            print("commands: \\quit, \\plan, \\tables, \\metrics")
            continue
        buffer.append(line)
        if ";" not in line:
            continue
        sql = "\n".join(buffer)
        buffer.clear()
        try:
            if show_plan and sql.lstrip().upper().startswith("SELECT"):
                _print_results(client.execute("EXPLAIN " + sql), as_json)
            _print_results(client.execute(sql), as_json)
        except (RemoteDatabaseError, OSError) as error:
            code = getattr(error, "code", "CONNECTION_ERROR")
            print(f"{code}: {error}", file=sys.stderr)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="redoubtdb")
    parser.add_argument("-c", "--command")
    parser.add_argument("-f", "--file", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7432)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--json", action="store_true")
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    if arguments.command and arguments.file:
        raise SystemExit("choose either --command or --file")
    with Client(arguments.host, arguments.port, arguments.timeout) as client:
        try:
            if arguments.command:
                _print_results(client.execute(arguments.command), arguments.json)
                return
            if arguments.file:
                _print_results(
                    client.execute(arguments.file.read_text(encoding="utf-8")),
                    arguments.json,
                )
                return
            raise SystemExit(_run_interactive(client, arguments.json))
        except RemoteDatabaseError as error:
            print(f"{error.code}: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        except OSError as error:
            print(f"CONNECTION_ERROR: {error}", file=sys.stderr)
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
