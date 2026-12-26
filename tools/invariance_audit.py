"""Offline decoder swaps, unsharded K=5 checks and zero-fill event traces."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from attention import BLOCKS
from mask_export import SUBSETS
from padding_analysis import record, verify
from padding_study import CHANNEL_IDS, diagnostic_images
from paired import assignment, digest, replay, require, table
from paired_cross import crossed
from postprocess import nms
from val_score import evaluate, metrics, restored
from val_trace import inspect


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def decoder(run, truth, images):
    verify(run, "A", diagnostic_images(images))
    edges = run / "report-A/edges.csv"
    require(
        digest(edges) == json.loads((run / "A.done").read_text())[edges.name],
        "Edge table",
    )
    events = defaultdict(lambda: defaultdict(list))
    for row in read(edges):
        events[int(row["image"])][row["base"], int(row["block"])].append(row)
    for item in images:
        number = item["id"]
        if number not in events:
            continue
        dense, labels = record(run, "A", number, SUBSETS)
        views = []
        for planes, channels in zip(dense, labels, strict=True):
            rows = replay(planes, channels)
            views.append((number, planes, channels, rows, nms(rows)))
        for (base, block), changes in events.pop(number).items():
            start = int(base, 2)
            stop = start | (8 >> BLOCKS.index(block))
            responses = defaultdict(dict)
            for key, selected in crossed((views[start], views[stop])):
                metric = evaluate(truth, [number], [1], restored(selected, item, [1]))
                result = metric.evalImgs[0]
                for row in changes:
                    target = int(row["annotation"])
                    index = result["gtIds"].index(target)
                    column = {"0.5": 0, "0.75": 5}[row["iou"]]
                    responses[target, column][key] = int(
                        result["gtMatches"][column, index] > 0
                    )
            for row in changes:
                target = int(row["annotation"])
                hits = responses[target, {"0.5": 0, "0.75": 5}[row["iou"]]]
                require(
                    hits["1111"] - hits["0000"] == int(row["sign"]), "Hybrid endpoint"
                )
                yield dict(
                    image=number,
                    annotation=target,
                    iou=row["iou"],
                    base=base,
                    block=block,
                    score_sufficient=int(hits["1100"] == hits["1111"]),
                    box_sufficient=int(hits["0011"] == hits["1111"]),
                    **{"hit_" + key: value for key, value in hits.items()},
                )
    require(not events, "Missing edge images")


def zero_events(run, truth, images):
    seal = json.loads((run / "B.json").read_text())
    events = run / "report-B/events.csv"
    require(
        digest(events) == json.loads((run / "B.done").read_text())[events.name],
        "Event table",
    )
    items = {item["id"]: item for item in images}
    categories = sorted(truth.cats)
    coco_labels = np.array([categories.index(number) for number in CHANNEL_IDS])
    for row in read(events):
        if (row["reference"], row["variant"]) != ("mask", "zero"):
            continue
        number = int(row["image"])
        name = f"B/{number}.npz"
        require(digest(run / name) == seal["files"][name], name)
        dense, labels = record(run, "B", number, seal["names"])
        location = max(int(row["before"]), int(row["after"]))
        for case, side in (("mask", "before"), ("zero", "after")):
            index = seal["names"].index(case)
            details, stage = inspect(
                (number, dense[index], coco_labels[labels[index]], None, None),
                location,
                items[number],
                int(row["category"]),
                truth.anns[int(row["annotation"])],
                float(row["iou"]),
                0.15,
                truth,
                None,
            )
            require((stage == "hit") == (int(row[side]) == location), "Zero replay")
            row[case + "_stage"] = stage
            for field in ("label", "score", "iou", "suppressor", "assigned"):
                row[f"{case}_{field}"] = details[field]
        yield row


def direct(run, truth, images):
    seal = verify(run, "B", images)
    names = seal["names"]
    predictions = defaultdict(list)
    for item in images:
        number = item["id"]
        dense, labels = record(run, "B", number, names)
        for name, planes, channels in zip(names, dense, labels, strict=True):
            selected = nms(replay(planes, channels))
            predictions[name].extend(restored(selected, item, CHANNEL_IDS))
    ap = {
        row["name"]: row
        for row in read(run / "report-B/ap.csv")
        if row["cutoff"] == "0.15"
    }
    ids = [item["id"] for item in images]
    for name in names:
        metric = evaluate(truth, ids, sorted(CHANNEL_IDS), predictions[name])
        matches, errors = [], []
        for result in metric.evalImgs:
            if result is None:
                continue
            image, category = result["image_id"], result["category_id"]
            for index, target in enumerate(result["gtIds"]):
                if result["gtIgnore"][index]:
                    continue
                locations = [
                    metric.cocoDt.anns[int(value)]["location"] if value else -1
                    for value in result["gtMatches"][[0, 5], index]
                ]
                matches.append((image, category, target, *locations))
            fp = (~result["dtIgnore"] & (result["dtMatches"] == 0)).sum(1)[[0, 5]]
            if fp.any():
                errors.append((image, category, *fp))
        with np.load(run / f"{name}-0.15-5000.npz") as saved:
            require(
                np.array_equal(saved["matches"], sorted(matches)), name + " locations"
            )
            require(np.array_equal(saved["fp"], sorted(errors)), name + " FP")
        values = metrics(metric)
        require(
            all(
                abs(value - float(ap[name][key])) < 1e-6
                for key, value in values.items()
            ),
            name + " AP",
        )
        yield dict(
            name=name,
            images=len(images),
            eligible=len(matches),
            detections=len(predictions[name]),
            **values,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    images = assignment(args.archive)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
        table(args.run / "decoder.csv", decoder(args.run, truth, images))
        table(args.run / "audit.csv", direct(args.run, truth, images))
        table(args.run / "zero.csv", zero_events(args.run, truth, images))
