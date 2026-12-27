"""Paired image bootstrap and all-IoU ledgers for the two ORT deployments."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_generations import MANIFEST
from generation_run import TAGS
from paired import digest, require, table
from val_stats import interval, ratios, resample_ap, weights

IOUS = range(50, 100, 5)


def ap_delta(folder, ids):
    draws = np.vstack((np.ones(len(ids)), weights(len(ids), 1, 2000, 11602)))
    score = json.loads((folder / "score-0.15.json").read_text())
    results = []
    for tag in TAGS:
        with np.load(folder / f"{tag}-0.15.npz") as source:
            values, support = resample_ap(source, ids, 1, draws)
        require(abs(values[0] - score[tag]["ap"]) < 1e-6, "AP reconstruction")
        results.append((values, support))
    (before, classes), (after, other) = results
    require(np.array_equal(classes, other), "Class support")
    delta = after - before
    low, high, valid = interval(delta[1:])
    return dict(
        delta=delta[0],
        low=low,
        high=high,
        valid=valid,
        classes=classes[0],
        changed_support=np.sum(classes[1:] != classes[0]),
    )


def outcomes(first, second):
    require(
        first.shape == second.shape
        and first.shape[1] == 13
        and np.array_equal(first[:, :3], second[:, :3]),
        "Annotation keys",
    )
    hit, found = first[:, 3:] >= 0, second[:, 3:] >= 0
    return np.stack((hit & found, hit & ~found, ~hit & found, ~hit & ~found), axis=-1)


def ledger(folder, ids, categories, cutoff, draws):
    with (folder / f"geometry-{cutoff}.csv").open() as stream:
        records = list(csv.DictReader(stream))
    require([int(row["image"]) for row in records] == ids, "Pair order")
    cap = np.array([int(row["cap"]) for row in records], bool)
    images = {number: index for index, number in enumerate(ids)}
    gt, false = [], []
    for tag in TAGS:
        with np.load(folder / f"{tag}-{cutoff}.npz") as source:
            gt.append(source["matches"])
            false.append(source["fp"])
    first, second = gt
    changes = outcomes(*gt)
    keys = [
        "image",
        "category",
        "gt",
        *(f"{tag}_{iou}" for tag in TAGS for iou in IOUS),
    ]
    table(
        folder / f"gt-{cutoff}.csv",
        (
            dict(zip(keys, row, strict=True))
            for row in np.column_stack((first, second[:, 3:]))
        ),
    )
    totals = np.zeros((len(ids), 10, 7), np.int64)
    classes = np.zeros((max(categories) + 1, 10, 7), np.int64)
    for rows, columns, values in (
        (first, slice(4), changes),
        (false[0], 5, false[0][:, 2:]),
        (false[1], 6, false[1][:, 2:]),
    ):
        np.add.at(
            totals[:, :, columns], [images[number] for number in rows[:, 0]], values
        )
        np.add.at(classes[:, :, columns], rows[:, 1], values)
    require(
        np.array_equal(classes.sum(0), totals.sum(0))
        and np.all(totals[:, :, :4].sum((0, 2)) == len(first)),
        "Conservation",
    )
    for column, iou in enumerate(IOUS):
        data = totals[:, column]
        if draws is not None:
            rates = ratios(data, 1, draws)
            del rates["replaced"]
            yield "interval", dict(iou=iou, **rates)
        for group, mask in (
            ("all", np.ones_like(cap)),
            ("filled", cap),
            ("unfilled", ~cap),
        ):
            if mask.any():
                yield (
                    "counts",
                    counts(cutoff, iou, group, 0, mask.sum(), data[mask].sum(0)),
                )
        for category in categories:
            yield (
                "counts",
                counts(
                    cutoff,
                    iou,
                    "category",
                    category,
                    len(ids),
                    classes[category, column],
                ),
            )


def counts(cutoff, iou, group, category, images, values):
    common, lost, gained, missed, _, before, after = values
    row = dict(
        cutoff=cutoff,
        iou=iou,
        group=group,
        category=category,
        images=images,
        gt=common + lost + gained + missed,
    )
    changes = dict(
        common=common,
        lost=lost,
        gained=gained,
        missed=missed,
        net=gained - lost,
        v8_fp=before,
        ranked_fp=after,
        delta_fp=after - before,
    )
    return dict(
        **row,
        **changes,
        **{key + "_per_1k": 1000 * value / images for key, value in changes.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    ids = [item["id"] for item in manifest["images"]]
    categories = sorted(map(int, manifest["categories"]))
    tables = {"counts": [], "interval": []}
    for cutoff in (0.15, 0.001):
        for name, row in ledger(
            folder,
            ids,
            categories,
            cutoff,
            weights(len(ids), 1, 10000, 11601) if cutoff == 0.15 else None,
        ):
            tables[name].append(row)
    for name, rows in tables.items():
        table(folder / f"{name}.csv", rows)
    table(folder / "ap_delta.csv", [ap_delta(folder, ids)])
