"""Render the paired val2017 figures from public CSVs only."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read(folder, name):
    with (folder / (name + ".csv")).open() as source:
        return list(csv.DictReader(source))


def finish(fig, folder, name):
    for axis in fig.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        axis.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.savefig(folder / (name + ".png"), dpi=160)
    plt.close(fig)


def changes(folder):
    rows = read(folder, "counts")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey="row")
    for column, active in enumerate((1, 5)):
        for index, threshold in enumerate(("0.5", "0.75")):
            axis = axes[index, column]
            data = [
                row
                for row in rows
                if row["reference"] == f"A{active}-world-ort32-mask"
                and row["variant"].endswith("-zero_control")
                and row["category"] == "0"
                and row["iou"] == threshold
            ]
            for field, offset, label, color in (
                ("loss", -0.14, "Lost", "#b44823"),
                ("gain", 0.14, "Gained", "#007a74"),
            ):
                mean, low, high = [
                    np.array([float(row[field + suffix]) * 1000 for row in data])
                    for suffix in ("", "_low", "_high")
                ]
                axis.errorbar(
                    np.arange(5) + offset,
                    mean,
                    yerr=[mean - low, high - mean],
                    fmt="o",
                    label=label,
                    color=color,
                    capsize=4,
                )
            axis.set_title(
                f"K = {active}   /   GT IoU ≥ {float(threshold):.2f}",
                loc="left",
                weight="bold",
            )
            axis.set_xticks(range(5), [f"{float(row['cutoff']):.2f}" for row in data])
            axis.set_ylim(bottom=0)
            if index:
                axis.set_xlabel("Minimum score")
            if not column:
                axis.set_ylabel("Matches per 1,000 GT")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "World  /  Admitting zero rows at fixed width  /  95% image bootstrap intervals",
        weight="bold",
    )
    finish(fig, folder, "changes")


def tradeoff(folder):
    rows = read(folder, "budgets")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for model, label, color in (
        ("world", "YOLOv8s-worldv2", "#31588d"),
        ("yoloe", "YOLOE-v8s", "#007a74"),
    ):
        data = [row for row in rows if row["model"] == model]
        for axis, field in zip(axes, ("ips", "p95_ms")):
            values = [float(row[field]) for row in data]
            axis.plot(range(3), values, "o-", label=label, color=color, lw=2)
            for index, value in enumerate(values):
                offset = 8 if (model == "yoloe") == (field == "ips") else -16
                axis.annotate(
                    f"{value:.1f}",
                    (index, value),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                )
            axis.set_xticks(range(3), ["1", "2", "4"])
            axis.set_xlabel("Images per call")
            axis.margins(x=0.12, y=0.24)
    axes[0].set_title("Throughput (images/s)", weight="bold")
    axes[1].set_title("Whole-call P95 (ms)", weight="bold")
    fig.suptitle("T4  /  TensorRT through CPU NMS  /  80 shared prompts", weight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    finish(fig, folder, "tradeoff")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    changes(folder)
    tradeoff(folder)
