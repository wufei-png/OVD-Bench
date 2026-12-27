"""Replay v1.18 Empty losses and decoder counterfactuals from sealed winners."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from padding_analysis import record
from padding_study import CHANNEL_IDS
from paired import assignment, digest, replay, require, table
from postprocess import nms
from val_score import evaluate, restored, suppress
from val_trace import overlap, padded

FLOORS = (0.15, 0.001)
IOU = (0.5, 0.75)
FACTORS = ("cutoff", "label", "rank", "suppression", "geometry", "scores")
SWAPS = ("10000", "01000", "00100", "00010", "00001", "10100")
MASK, EMPTY = "00000", "11111"


def ledger(run, name, floor):
    with np.load(run / f"{name}-{floor}-5000.npz") as archive:
        matches = defaultdict(dict)
        for image, category, target, primary, strict in archive["matches"]:
            key = category, target
            require(key not in matches[image], "Duplicate GT")
            matches[image][key] = (primary, strict)
        errors = defaultdict(dict)
        for image, category, primary, strict in archive["fp"]:
            require(category not in errors[image], "Duplicate FP")
            errors[image][category] = (primary, strict)
    require(sum(map(len, matches.values())) == 15585, "GT coverage")
    return matches, errors


def decode(views, floor, bits, bypass=False):
    gate, label, rank, suppression, geometry = map(int, bits)
    rows = replay(views[gate][0], views[label][1], floor)
    locations = rows[:, 0].astype(int)
    rows[:, 2] = views[rank][0][4, locations]
    rows[:, 3:] = views[suppression][0][:4, locations].T
    if bypass:
        kept = rows[np.argsort(-rows[:, 2], kind="stable")]
        parents = None
    else:
        kept, parents = suppress(rows)
    if geometry != suppression:
        kept[:, 3:] = views[geometry][0][:4, kept[:, 0].astype(int)].T
    return rows, parents, kept


def evaluate_image(truth, item, kept):
    predictions = restored(kept, item, CHANNEL_IDS)
    metric = evaluate(truth, [item["id"]], sorted(CHANNEL_IDS), predictions)
    matches, errors, assigned = {}, {}, {}
    for result in metric.evalImgs:
        if result is None:
            continue
        category = result["category_id"]
        locations = [metric.cocoDt.anns[key]["location"] for key in result["dtIds"]]
        for index, location in enumerate(locations):
            assigned[location] = tuple(result["dtMatches"][[0, 5], index].astype(int))
        for index, target in enumerate(result["gtIds"]):
            if result["gtIgnore"][index]:
                continue
            matches[category, target] = tuple(
                metric.cocoDt.anns[int(key)]["location"] if key else -1
                for key in result["gtMatches"][[0, 5], index]
            )
        fp = (~result["dtIgnore"] & (result["dtMatches"] == 0)).sum(1)[[0, 5]]
        if fp.any():
            errors[category] = tuple(fp)
    return matches, errors, assigned, predictions


def trace(item, target, column, location, views, direct, evaluation, floor):
    rows, parents, _ = direct
    _, _, assigned, detections = evaluation
    dense, labels = views[1]
    score = dense[4, location]
    label = CHANNEL_IDS[labels[location]]
    box = dense[:4, location]
    single = np.array([[location, labels[location], score, *box]], np.float32)
    converted = restored(single, item, CHANNEL_IDS)
    iou = overlap(converted[0]["bbox"], target["bbox"]) if converted else None
    row = dict(
        location=location,
        mask_score=views[0][0][4, location],
        empty_score=score,
        empty_label=label,
        empty_iou=iou,
        rank=None,
        parent=None,
        parent_score=None,
        parent_iou=None,
        category_rank=None,
        assigned=None,
    )
    wrong = label != target["category_id"]
    if score < np.float32(floor):
        stage = "cutoff"
    else:
        index = np.searchsorted(rows[:, 0], location)
        require(rows[index, 0] == location, "Missing candidate")
        row["rank"] = int(
            (rows[:, 2] > score).sum() + (rows[:index, 2] == score).sum() + 1
        )
        parent = parents[index]
        if parent >= 0:
            row.update(
                parent=int(rows[parent, 0]),
                parent_score=rows[parent, 2],
                parent_iou=overlap(padded(box), padded(rows[parent, 3:])),
            )
            stage = "nms"
        elif not converted:
            stage = "clip"
        else:
            group = [
                entry["location"]
                for entry in detections
                if entry["category_id"] == label
            ]
            row["category_rank"] = group.index(location) + 1
            if row["category_rank"] > 100:
                stage = "cap"
            else:
                row["assigned"] = assigned[location][column]
                if iou < IOU[column]:
                    stage = "localization"
                else:
                    stage = "competition"
    row["stage"] = "class" if wrong else stage
    return row


def loss_replay(item, truth, views, floor, expected):
    evaluations = {}
    for bits in (MASK, EMPTY):
        direct = decode(views, floor, bits)
        evaluation = evaluate_image(truth, item, direct[2])
        require(evaluation[:2] == expected[bits], (item["id"], floor, bits))
        evaluations[bits] = evaluation[0]
    losses = []
    for key, before in evaluations[MASK].items():
        category, annotation = key
        for column, location in enumerate(before):
            if location < 0 or evaluations[EMPTY][key][column] >= 0:
                continue
            target = truth.anns[annotation]
            require(CHANNEL_IDS[views[0][1][location]] == category, "Wrong Mask label")
            losses.append(
                dict(
                    image=item["id"],
                    category=category,
                    annotation=annotation,
                    floor=floor,
                    iou=IOU[column],
                    **trace(
                        item, target, column, location, views, direct, evaluation, floor
                    ),
                )
            )
    if not losses:
        return []
    for bits in (*SWAPS, *(inverse(code) for code in SWAPS), "bypass"):
        bypass = bits == "bypass"
        kept = decode(views, floor, EMPTY if bypass else bits, bypass)[2]
        matches = evaluate_image(truth, item, kept)[0]
        for row in losses:
            key = row["category"], row["annotation"]
            row["loc_" + bits] = matches[key][IOU.index(row["iou"])]
    return losses


def inverse(code):
    return "".join("1" if bit == "0" else "0" for bit in code)


def width_case(views):
    reference = None
    for name, view in views.items():
        rows = replay(*view, 0.001)
        kept, parents = suppress(rows)
        require(np.array_equal(kept, nms(rows)), "NMS mismatch")
        index = np.flatnonzero(rows[:, 0] == 32385).item()
        if reference is None:
            reference = rows, kept
        else:
            before, survivors = reference
            require(np.array_equal(before[:, 0], rows[:, 0]), "Width membership")
            changed = np.flatnonzero(before[:, 1] != rows[:, 1])
            require(changed.tolist() == [index], "Width candidate labels")
            require(np.array_equal(survivors[:, :2], kept[:, :2]), "Width survivors")
        parent = parents[index]
        require(parent >= 0, "Expected suppression")
        yield dict(
            image=456559,
            location=32385,
            name=name,
            category=CHANNEL_IDS[int(rows[index, 1])],
            score=rows[index, 2],
            candidates=len(rows),
            survivors=len(kept),
            parent=int(rows[parent, 0]),
            parent_score=rows[parent, 2],
            parent_iou=overlap(padded(rows[index, 3:]), padded(rows[parent, 3:])),
        )


def run_replay(run, archive, output, evidence):
    require(not output.resolve().is_relative_to(run.resolve()), "Private run tree")
    images = assignment(archive)
    require(digest(run / "B.json") == evidence["B"]["seal"], "Unexpected run")
    seal = json.loads((run / "B.json").read_text())
    require(seal["identity"] == digest(run / "identity.json"), "Private identity")
    require(seal["ids"] == [item["id"] for item in images], "Manifest")
    names = seal["names"]
    ledgers = {
        (bits, floor): ledger(run, name, floor)
        for bits, name in ((MASK, "mask"), (EMPTY, "empty"))
        for floor in FLOORS
    }
    truth = COCO("instances_val2017.json")
    losses = []
    output.mkdir(parents=True, exist_ok=True)
    for index, item in enumerate(images, 1):
        number = item["id"]
        path = f"B/{number}.npz"
        require(digest(run / path) == seal["files"][path], path)
        dense, labels = record(run, "B", number, names)
        views = dict(zip(names, zip(dense, labels, strict=True), strict=True))
        if number == 456559:
            table(
                output / "width.csv",
                width_case({key: views[key] for key in ("mask", "exact")}),
            )
        local = COCO()
        local.dataset = dict(
            images=[truth.imgs[number]],
            categories=list(truth.cats.values()),
            annotations=truth.imgToAnns[number],
        )
        local.createIndex()
        for floor in FLOORS:
            expected = {
                bits: tuple(book[number] for book in ledgers[bits, floor])
                for bits in (MASK, EMPTY)
            }
            losses.extend(
                loss_replay(
                    item,
                    local,
                    (views["mask"], views["empty"]),
                    floor,
                    expected,
                )
            )
        if index % 500 == 0:
            print(index, len(losses), file=sys.stderr, flush=True)
    table(output / "losses.csv", losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    with redirect_stdout(None):
        run_replay(
            args.run, args.archive, args.output, json.loads(args.evidence.read_text())
        )
