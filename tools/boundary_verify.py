"""Cross-check VOC assignment with COCOeval and audit the sealed treatment feeds."""

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.cocoeval import COCOeval

from boundary_replay import table
from boundary_transfer import DIRECTIONS, GRID, unpack
from boundary_voc import CATEGORIES, match
from paired import digest, hashed, require
from postprocess import nms
from val_score import restored


def check(planes, indices, item):
    scores = planes[4:].max(0)
    labels = planes[4:].argmax(0)
    rows = np.column_stack((indices, labels, scores, planes[:4].T)).astype(np.float32)
    candidates = nms(rows[scores >= np.float32(0.15)])
    detections = restored(candidates, item, CATEGORIES)
    metric = COCOeval(iouType="bbox")
    metric.params.iouThrs = np.array([0.5, 0.75])
    metric.ious = {}
    for g in item["gt"]:
        x, y, r, b = g["box"]
        box = [x, y, r - x, b - y]
        metric._gts[1, g["category"]].append(
            dict(
                id=g["id"],
                bbox=box,
                area=box[2] * box[3],
                ignore=g["difficult"],
                iscrowd=0,
            )
        )
    for row in detections:
        box = row["bbox"]
        metric._dts[1, row["category_id"]].append(
            dict(
                id=row["location"] + 1,
                bbox=box,
                area=box[2] * box[3],
                score=row["score"],
            )
        )
    hits = [{}, {}]
    fp = [0, 0]
    for cat in CATEGORIES:
        metric.ious[1, cat] = metric.computeIoU(1, cat)
        record = metric.evaluateImg(1, cat, [0, 1e10], 100)
        if not record:
            continue
        for i in (0, 1):
            for j, key in enumerate(record["gtIds"]):
                if not record["gtIgnore"][j]:
                    hits[i][key] = int(record["gtMatches"][i, j]) - 1
            fp[i] += int(np.sum((record["dtMatches"][i] == 0) & ~record["dtIgnore"][i]))
    for i, t in enumerate(metric.params.iouThrs):
        require(match(detections, item["gt"], t) == (hits[i], fp[i]), item["id"])


def audit(folder, run, output):
    public = Path(__file__).resolve().parents[1] / "results/boundary"
    evidence = json.loads((public / "voc/evidence.json").read_text())
    for name in ("mask.jsonl", "admit.jsonl"):
        require(digest(run / name) == evidence[name], name)
    require(digest(public / "inputs.json") == evidence["inputs.json"], "input manifest")
    pinned = json.loads((public / "inputs.json").read_text())
    for name, sha in pinned.items():
        require(digest(folder / name) == sha, name)
    require(evidence["mask.jsonl"] == (run / "receipt").read_text().strip(), "receipt")
    items = {
        item["id"]: item
        for item in json.loads((folder / "voc.json").read_text())["images"]
    }
    bank = np.load(folder / "bank.npy")
    text = np.zeros((1, 80, 512), np.float32)
    text[0, :7] = bank
    mean = bank[:6].astype(float).mean(0)
    plans = {}
    with (run / "mask.jsonl").open() as source:
        for row in map(json.loads, source):
            require(row["text"] == hashed(text), "Mask feed")
            plans[row["model"], row["image"]] = row["plans"]
            check(
                unpack(row["planes"], np.float32).reshape(10, -1),
                np.arange(33600),
                items[row["image"]],
            )
    differences = []
    count = 0
    with (run / "admit.jsonl").open() as source:
        for row in map(json.loads, source):
            model, name, direction, t = (
                row["model"],
                row["image"],
                row["direction"],
                row["t"],
            )
            if direction in DIRECTIONS:
                end = bank[6] if direction == "empty" else 0.0
                fill = mean + t * (end - mean)
            else:
                fill = mean if row["kind"] == "mean" else bank[0]
            text[0, 6:] = fill
            require(hashed(text) == row["text"], "admission feed")
            indices = unpack(row["indices"], np.int32)
            check(
                unpack(row["planes"], np.float32).reshape(10, -1), indices, items[name]
            )
            count += 1
            if row["kind"] not in ("fixed", "low", "high"):
                continue
            points = plans[model, name][direction]["points"]
            point = (
                points[GRID.index(t)]
                if row["kind"] == "fixed"
                else points[-2 if row["kind"] == "low" else -1]
            )
            before, after = point["first"], row["first"]
            if before == after:
                continue

            def slots(first):
                if not first:
                    return set()
                size = np.prod(first["shape"])
                bits = np.unpackbits(unpack(first["bits"], np.uint8))[:size].reshape(
                    first["shape"]
                )
                return {
                    (first["block"], *map(int, index)) for index in np.argwhere(bits)
                }

            left, right = slots(before), slots(after)
            for side, delta in (
                ("forecast_only", left - right),
                ("observed_only", right - left),
            ):
                for block, head, y, x in sorted(delta):
                    differences.append(
                        dict(
                            model=model,
                            image=name,
                            direction=direction,
                            kind=row["kind"],
                            t=t,
                            side=side,
                            block=block,
                            head=head,
                            y=y,
                            x=x,
                        )
                    )
    require(len(plans) == 512 and count == 21504, "VOC coverage")
    table(output, differences)
    print(
        len(plans) + count,
        "paired feeds and assignments checked",
        len(differences),
        "slot differences",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "run", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    audit(args.folder, args.run, args.output)
