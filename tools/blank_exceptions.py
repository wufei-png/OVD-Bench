"""Post hoc CPU audit: directly replay downstream losses and the two D64 examples."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from blank_report import details, rows
from blank_run import ARMS, read
from empty_replay import FLOORS, IOU, evaluate_image
from padding_study import CHANNEL_IDS
from paired import assignment, digest, replay, require, table
from postprocess import nms
from val_score import suppress
from val_trace import overlap, padded

DOWNSTREAM = (("0000", "0111"), ("1000", "1111"))
EXPLORATORY = {0.50: (546837, "1000"), 0.1155: (487901, "1110")}


def pattern(row, floor):
    return "".join(
        str(int(np.float32(row["score_" + arm]) >= np.float32(floor))) for arm in ARMS
    )


def losses(row, floor):
    hits = pattern(row, floor)
    for left, right in DOWNSTREAM:
        if hits[ARMS.index(left)] == "1" and hits[ARMS.index(right)] == "0":
            yield left, right


def stage(entry, category, iou):
    if entry["winner"] != category:
        return "class"
    if entry["rank"] is None:
        return "cutoff"
    if entry["parent"] is not None:
        return "nms"
    if entry["eval_rank"] is None:
        return "clip"
    if entry["eval_rank"] > 100:
        return "cap"
    if entry["gt_iou"] < iou:
        return "localization"
    return "competition"


def audit_image(item, truth, raw, rows_for_image, floor):
    contexts = {}
    for arm, planes in zip(ARMS, raw, strict=True):
        labels = planes[4:].argmax(axis=0)
        dense = np.vstack((planes[:4], planes[4 + labels, np.arange(len(labels))]))
        candidates = replay(dense, labels, floor)
        selected = nms(candidates)
        compiled, parents = suppress(candidates)
        require(np.array_equal(selected, compiled), "NumPy NMS")
        with redirect_stdout(None):
            evaluation = evaluate_image(truth, item, selected)
        contexts[arm] = planes, (candidates, parents, selected), evaluation
    for row in rows_for_image:
        category, target = int(row["category"]), int(row["annotation"])
        iou = float(row["iou"])
        column = IOU.index(iou)
        hits = pattern(row, floor)
        for index, arm in enumerate(ARMS):
            matched = contexts[arm][2][0][category, target][column]
            expected = int(row["loc_" + arm]) if hits[index] == "1" else -1
            require(matched == expected, f"Independent location {target}/{arm}/{floor}")
            if matched >= 0:
                require(
                    raw[index, 4 + CHANNEL_IDS.index(category), matched]
                    == np.float32(row["score_" + arm]),
                    "Independent score",
                )
        if floor in EXPLORATORY:
            annotation, expected = EXPLORATORY[floor]
            if target != annotation or iou != 0.5:
                continue
            require(hits == expected, "D64 exploration")
        for left, right in losses(row, floor):
            location = int(row["loc_" + left])
            before, after = (
                details(contexts[arm], item, truth.anns[target], location, column)
                for arm in (left, right)
            )
            require(before["matched"] and not after["matched"], "Downstream transition")
            parent = after["parent"]
            previous, current = {}, {}
            previous_iou = None
            if parent is not None:
                previous, current = (
                    details(contexts[arm], item, truth.anns[target], parent, column)
                    for arm in (left, right)
                )
                source = contexts[left][0]
                previous_iou = overlap(
                    padded(source[:4, location]), padded(source[:4, parent])
                )
            yield dict(
                image=item["id"],
                category=category,
                annotation=target,
                iou=iou,
                floor=floor,
                exploratory=int(floor in EXPLORATORY),
                hits=hits,
                left=left,
                right=right,
                location=location,
                stage=stage(after, category, iou),
                before_score=before["score"],
                after_score=after["target_score"],
                winner=after["winner"],
                winning_score=after["score"],
                before_iou=before["gt_iou"],
                after_iou=after["gt_iou"],
                before_rank=before["rank"],
                after_rank=after["rank"],
                parent=after["parent"],
                parent_score=after["parent_score"],
                parent_iou=after["parent_iou"],
                prior_parent_score=previous.get("score"),
                prior_mutual_iou=previous_iou,
                prior_suppressor=previous.get("parent"),
                parent_gt_iou=current.get("gt_iou"),
                assigned=after["assigned"],
            )


def audit(archive, pilot, collection, folder, output):
    evidence = read(folder / "score.json")
    require(
        digest(folder / "breakpoints.csv") == evidence["files"]["breakpoints.csv"],
        "Breakpoints",
    )
    by_image = defaultdict(list)
    for row in rows(folder / "breakpoints.csv"):
        by_image[int(row["image"])].append(row)
    for path, key in ((pilot, "pilot"), (collection, "seal")):
        require(digest(path / "seal.json") == evidence[key], "Input seal")
    seals = {path: read(path / "seal.json")["files"] for path in (pilot, collection)}
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    results = []
    for index, item in enumerate(assignment(archive)):
        number = item["id"]
        records = by_image[number]
        floors = [
            floor
            for floor in FLOORS
            if any(list(losses(row, floor)) for row in records)
        ]
        if number == 384666:
            floors.extend(EXPLORATORY)
        if not floors:
            continue
        source = pilot if index < 64 else collection
        name = f"{number}.npy"
        require(digest(source / name) == seals[source][name], name)
        raw = np.load(source / name)
        for floor in floors:
            results.extend(audit_image(item, truth, raw, records, floor))
    require(sum(row["exploratory"] for row in results) == 2, "D64 cases")
    table(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "collection", "folder", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
