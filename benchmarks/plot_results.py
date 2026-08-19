"""Render a presentation-friendly benchmark summary from raw JSON results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_results(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def render(results: dict[str, Any], output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    navy = "#0b1220"
    panel = "#111c30"
    text = "#e5edf8"
    muted = "#91a4bd"
    cyan = "#38bdf8"
    green = "#34d399"
    amber = "#fbbf24"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.facecolor": panel,
            "axes.edgecolor": "#2a3a52",
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "text.color": text,
            "grid.color": "#26364d",
            "grid.alpha": 0.55,
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), facecolor=navy)
    figure.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.18, wspace=0.38)

    insert_rate = float(results["sequential_insert"]["rows_per_second"])
    axes[0].bar(["Sequential\ninsert"], [insert_rate], color=green, width=0.55)
    axes[0].set_title("Write throughput", fontweight="bold", pad=12)
    axes[0].set_ylabel("rows / second")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:.0f}k"))
    axes[0].text(0, insert_rate * 1.025, f"{insert_rate:,.0f}", ha="center", fontweight="bold")

    lookup = results["secondary_index_lookup"]
    labels = ["p50", "p95", "p99"]
    latencies = [float(lookup[f"{label}_ms"]) for label in labels]
    bars = axes[1].bar(labels, latencies, color=[cyan, "#60a5fa", amber], width=0.62)
    axes[1].set_title("Indexed lookup latency", fontweight="bold", pad=12)
    axes[1].set_ylabel("milliseconds — lower is better")
    for bar, value in zip(bars, latencies, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + max(latencies) * 0.035,
            f"{value:.3f}",
            ha="center",
            fontweight="bold",
        )

    recovery_rate = float(results["crash_recovery"]["wal_mib_per_second"])
    axes[2].bar(["WAL replay"], [recovery_rate], color=cyan, width=0.55)
    axes[2].set_title("Crash recovery throughput", fontweight="bold", pad=12)
    axes[2].set_ylabel("MiB / second")
    axes[2].text(0, recovery_rate * 1.025, f"{recovery_rate:.2f}", ha="center", fontweight="bold")

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y")
        axis.set_axisbelow(True)
        axis.margins(y=0.18)

    configuration = results["configuration"]
    metadata = results["metadata"]
    figure.suptitle("RedoubtDB performance baseline", fontsize=20, fontweight="bold", y=0.94)
    figure.text(
        0.5,
        0.845,
        f"{configuration['rows']:,} rows  •  {lookup['samples']:,} indexed lookups  •  "
        f"CPython {metadata['python']}  •  {metadata['machine']}",
        color=muted,
        ha="center",
        fontsize=10.5,
    )
    figure.text(
        0.5,
        0.055,
        "Embedded workload; results are a regression baseline, not a cross-database comparison.",
        color=muted,
        ha="center",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor=figure.get_facecolor(), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="benchmark result JSON")
    parser.add_argument("output", type=Path, help="output image path")
    arguments = parser.parse_args()
    render(load_results(arguments.input), arguments.output)


if __name__ == "__main__":
    main()
