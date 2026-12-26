"""Describe full decoder responses and image-cluster uncertainty from public rows."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from paired import BACKENDS, ROOT, require, table

PUBLIC = ROOT / "results" / "paired"
KEY = ("image", "category", "annotation", "iou")


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def keyed(rows):
    result = {tuple(row[field] for field in KEY): row for row in rows}
    require(len(result) == len(rows), "Duplicate object")
    return result


def response(row):
    changed = np.array(
        [row[f"hit_{index:04b}"] != row["hit_0000"] for index in range(16)]
    )
    gate, rank, suppression, geometry = np.indices((2,) * 4).reshape(4, -1).astype(bool)
    for name, pattern in (
        ("membership", gate),
        ("order", rank),
        ("nms_boxes", suppression),
        ("returned_boxes", geometry),
        ("order_or_returned", rank | geometry),
        ("order_and_returned", rank & geometry),
    ):
        if np.array_equal(changed, pattern):
            return name
    return "".join(str(int(flag)) for flag in changed)


def summarize(folder):
    traces = keyed(
        [
            row
            for row in read(PUBLIC / "traces.csv")
            if row["reference"] == "A1-world-ort32-mask"
            and row["variant"] == "A1-world-ort32-zero_control"
            and row["cutoff"] == "0.15"
        ]
    )
    executions = keyed(
        [
            row
            for row in read(folder / "backend_events.csv")
            if row["active"] == "1" and row["model"] == "world"
        ]
    )
    replay = keyed(read(folder / "decoder_events.csv"))
    require(
        {key for key, row in replay.items() if row["hit_0000"] != row["hit_1111"]}
        == traces.keys(),
        "A1 transition coverage",
    )
    images = {row["image"]: int(row["index"]) for row in read(PUBLIC / "images.csv")}
    totals = defaultdict(lambda: np.zeros(4, int))
    data = {iou: np.zeros((len(images), 5), int) for iou in ("0.5", "0.75")}
    for key, trace in traces.items():
        image, _, _, iou = key
        row, backend = replay[key], executions[key]
        pair = row["hit_0000"], row["hit_1111"]
        endpoints = [
            (backend[name + "_repeat"], backend[name + "_zero"]) for name in BACKENDS
        ]
        loss = trace["transition"] == "loss"
        require(endpoints[0] == pair and loss == (pair[0] == "1"), key)
        shared = all(current == pair for current in endpoints)
        low = (row["hit_low_mask"], row["hit_low_zero_control"]) == pair
        scores = row["hit_1100"] == pair[1]
        boxes = row["hit_0011"] == pair[1]
        totals[iou, trace["stage"], response(row)] += (loss, not loss, shared, low)
        data[iou][images[image]] += (1, shared, scores, boxes, low)
    table(
        folder / "responses.csv",
        (
            dict(
                iou=iou,
                stage=stage,
                response=pattern,
                lost=lost,
                gained=gained,
                all_backends=shared,
                at_low_floor=low,
            )
            for (iou, stage, pattern), (lost, gained, shared, low) in sorted(
                totals.items()
            )
        ),
    )
    table(folder / "conditional.csv", intervals(data))


def intervals(data):
    for iou, values in data.items():
        random = np.random.Generator(np.random.PCG64(11604))
        draws = np.concatenate(
            [
                values[random.integers(len(values), size=(50, len(values)))].sum(1)
                for _ in range(200)
            ]
        )
        valid = draws[draws[:, 0] > 0]
        for index, field in enumerate(
            ("all_backends", "scores", "boxes", "at_low_floor"), start=1
        ):
            low, high = np.percentile(valid[:, index] / valid[:, 0], [2.5, 97.5])
            yield dict(
                iou=iou,
                outcome=field,
                events=values[:, 0].sum(),
                images=np.count_nonzero(values[:, 0]),
                reproduced=values[:, index].sum(),
                reproduced_images=np.count_nonzero(values[:, index]),
                rate=values[:, index].sum() / values[:, 0].sum(),
                low=low,
                high=high,
                valid=len(valid),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
