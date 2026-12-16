"""Render the paired latency interval and the K=1 density control."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def plot(folder):
    real = [r for r in read(folder / "real-summary.csv") if r["stage"] == "total_us"]
    density = [r for r in read(folder / "density-summary.csv") if r["k"] == "1"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle(
        "YOLO-World   /   T4   •   FP32   •   fixed 80-class output", weight="bold"
    )
    y, lo, hi = (
        np.array(
            [
                [float(r[f]) for r in real]
                for f in ("median_image_delta", "lo95", "hi95")
            ]
        )
        / 1000
    )
    left.axhline(0, color="#526479", lw=1)
    left.errorbar(
        [r["k"] for r in real],
        y,
        yerr=[y - lo, hi - y],
        fmt="o",
        capsize=5,
        color="#006d77",
        lw=2,
    )
    left.set(
        title="COCO128  /  detector through CPU NMS",
        xlabel="Active score rows (K)",
        ylabel="Prefix CPU − mapped GPU (ms)",
    )
    left.margins(x=0.12, y=0.17)
    left.text(
        0.03,
        0.94,
        "Median across images, 95% bootstrap CI",
        transform=left.transAxes,
        va="top",
        fontsize=9,
    )
    for mode, name, color, marker in (
        ("full", "Full CPU", "#66768d", "s"),
        ("selected", "Prefix CPU", "#c35818", "^"),
        ("mapped", "Mapped GPU", "#006d77", "o"),
    ):
        right.plot(
            range(len(density)),
            [float(r[mode + "_p50"]) / 1000 for r in density],
            marker=marker,
            color=color,
            label=name,
            lw=2,
            ms=5,
        )
    right.set(
        title="Synthetic  /  K = 1, filter only",
        xlabel="Surviving locations (sampled levels)",
        ylabel="Filter P50 (ms)",
        yscale="log",
    )
    right.set_xticks(
        range(len(density)),
        [f"{int(r['density']):,}" for r in density],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    right.set_yticks(
        [0.06, 0.1, 0.2, 0.5, 1, 2], ["0.06", "0.1", "0.2", "0.5", "1", "2"]
    )
    right.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    right.set_ylim(0.05, 4)
    fig.savefig(folder / "rows.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
