"""Follow the high-cutoff Mask location when Empty recovers an annotation."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from empty_replay import EMPTY, IOU, decode, evaluate_image, ledger, trace
from padding_analysis import record
from padding_study import CHANNEL_IDS
from paired import assignment, digest, require, table
from postprocess import nms
from val_trace import overlap


def recoveries(run, archive, replay, evidence):
    require(not replay.resolve().is_relative_to(run.resolve()), "Private run tree")
    images = assignment(archive)
    require(digest(run / "B.json") == evidence["B"]["seal"], "Unexpected run")
    seal = json.loads((run / "B.json").read_text())
    names = seal["names"]
    truth = COCO("instances_val2017.json")
    matches, errors = ledger(run, "empty", 0.001)
    wanted = defaultdict(list)
    with (replay / "losses.csv").open() as source:
        for row in csv.DictReader(source):
            if float(row["floor"]) == 0.15:
                wanted[int(row["image"])].append(row)
    for item in images:
        number = item["id"]
        if number not in wanted:
            continue
        path = f"B/{number}.npz"
        require(digest(run / path) == seal["files"][path], path)
        dense, labels = record(run, "B", number, names)
        views = [
            (dense[names.index(key)], labels[names.index(key)])
            for key in ("mask", "empty")
        ]
        direct = decode(views, 0.001, EMPTY)
        require(np.array_equal(nms(direct[0]), direct[2]), "Low-cutoff Empty NMS")
        evaluation = evaluate_image(truth, item, direct[2])
        require(
            evaluation[:2] == (matches[number], errors[number]),
            "Low-cutoff Empty ledger",
        )
        detections = {row["location"]: row for row in evaluation[3]}
        for row in wanted.pop(number):
            column = IOU.index(float(row["iou"]))
            category, annotation = int(row["category"]), int(row["annotation"])
            target = truth.anns[annotation]
            location = int(row["location"])
            new = matches[number][category, annotation][column]
            details = trace(
                item, target, column, location, views, direct, evaluation, 0.001
            )
            result = dict(
                image=number,
                category=category,
                annotation=annotation,
                iou=IOU[column],
                original=location,
                recovered=new,
                old_stage="hit" if new == location else details["stage"],
                old_rank=details["rank"],
                old_parent=details["parent"],
                old_category_rank=details["category_rank"],
                old_assigned=details["assigned"],
                new_score=None,
                new_iou=None,
                new_rank=None,
            )
            if new >= 0:
                detection = detections[new]
                require(
                    detection["category_id"] == category
                    and detection["score"] < np.float32(0.15),
                    "Recovery",
                )
                require(evaluation[2][new][column] == annotation, "Recovery identity")
                require(CHANNEL_IDS[views[1][1][new]] == category, "Recovered label")
                ordered = [
                    key
                    for key, value in detections.items()
                    if value["category_id"] == category
                ]
                result.update(
                    new_score=detection["score"],
                    new_iou=overlap(detection["bbox"], target["bbox"]),
                    new_rank=ordered.index(new) + 1,
                )
            yield result
    require(not wanted, "Unknown images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    with redirect_stdout(None):
        table(
            args.replay / "recovery.csv",
            recoveries(
                args.run,
                args.archive,
                args.replay,
                json.loads(args.evidence.read_text()),
            ),
        )
