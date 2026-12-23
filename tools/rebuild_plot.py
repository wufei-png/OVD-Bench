"""Show every K=80 plan pair, grouped by profile or static graph."""

import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    with (folder / "agreement.csv").open() as file:
        rows = [row for row in csv.DictReader(file) if row["k"] == "80"]
    limit = max(10, 10 * np.ceil(max(int(row["changed_nms"]) for row in rows) / 10))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for axis, model, title in zip(
        axes, ("world", "yoloe"), ("YOLOv8s-worldv2", "YOLOE-v8s"), strict=True
    ):
        groups = ["opt5", "opt80"]
        if model == "world":
            groups += ["static", "mask"]
        labels = [f"{group} {trial}" for group in groups for trial in (1, 2, 3)]
        indices = {
            f"{model}-{label.replace(' ', '-')}": index
            for index, label in enumerate(labels)
        }
        values = np.full((len(labels), len(labels)), np.nan)
        for row in rows:
            if row["model"] == model:
                left = indices[row["reference"]]
                right = indices[row["variant"]]
                values[left, right] = values[right, left] = int(row["changed_nms"])
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=limit)
        for (vertical, horizontal), value in np.ndenumerate(values):
            if vertical != horizontal:
                axis.text(
                    horizontal,
                    vertical,
                    str(int(value)),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if value > limit * 0.6 else "#102941",
                )
        for boundary in range(3, len(labels), 3):
            axis.axhline(boundary - 0.5, color="#56738a", lw=1)
            axis.axvline(boundary - 0.5, color="#56738a", lw=1)
        axis.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.tick_params(length=0, labelsize=9)
        axis.set_title(title, weight="bold")
    fig.suptitle(
        "Images with different final IDs out of 128   /   T4, K=80", weight="bold"
    )
    fig.colorbar(image, ax=axes, shrink=0.75, aspect=26)
    fig.savefig(folder / "rebuilds.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
