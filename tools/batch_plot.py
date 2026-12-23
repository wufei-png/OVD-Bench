"""Plot throughput and whole-call latency through CPU NMS."""

import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "latency.csv").open() as file:
        rows = [row for row in csv.DictReader(file) if row["stage"] == "nms_end"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharey="row", sharex=True)
    for column, (model, title) in enumerate(
        (("world", "YOLOv8s-worldv2"), ("yoloe", "YOLOE-v8s"))
    ):
        axes[0, column].set_title(title, weight="bold")
        axes[1, column].set_xlabel("Images per call")
        for backend, label, color, marker in (
            ("ort32", "ORT FP32", "#244c80", "o"),
            ("ort16", "ORT mixed FP16", "#008675", "s"),
            ("trt16", "TensorRT FP16 enabled", "#b54e16", "^"),
        ):
            data = {
                int(row["batch"]): row
                for row in rows
                if row["backend"] == backend and row["model"] == model
            }
            for axis, field in zip(axes[:, column], ("images_per_s", "p95_ms")):
                values = [float(data[size][field]) for size in (1, 2, 4, 8)]
                axis.plot(
                    range(4), values, marker=marker, lw=2, color=color, label=label
                )
                axis.annotate(
                    f"{values[-1]:.1f}",
                    (3, values[-1]),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                )
    for axis in axes.flat:
        axis.set_xticks(range(4), ["1", "2", "4", "8"])
        axis.set_xlim(-0.15, 3.45)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Throughput (images/s)")
    axes[1, 0].set_ylabel("P95 per call (ms)")
    fig.suptitle(
        "T4  /  GPU input through CPU NMS  /  1280 px, 80 prompts", weight="bold"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="lower center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    fig.savefig(folder / "batch.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
