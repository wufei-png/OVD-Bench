"""Rematch v1.17 returned-row counterfactuals on CPU. Run in scratch."""

import json
import sys
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou

from check_generations import MANIFEST
from open_runtime import ranked_rows
from paired import ROOT, digest, require, table
from val_score import restored, suppress

OUT = Path(__file__).resolve().parents[1] / "results/candidates"
CACHE = "51fd3ba3c5328e8dc7b08b4fd78e5a13e38a825a834dea8212a50c56dbb9c272"
ARMS = ("returned", "geometry", "nms", "geometry_nms")


def select(raw, arm):
    rows = ranked_rows(raw[None], 80, 0 if arm == "returned" else 0.001)
    if "geometry" in arm:
        # First in archived order per exact padded xyxy, including tied scores.
        _, first = np.unique(raw[: len(rows), :4], axis=0, return_index=True)
        rows = rows[np.sort(first)]
    if "nms" in arm:
        rows, _ = suppress(rows)
    return rows


def support(p, detections):
    targets = lost.get(p, [])
    if not targets:
        return
    boxes = [d["bbox"] for d in detections]
    cats = np.array([d["category_id"] for d in detections])
    scores = np.array([d["score"] for d in detections])
    for c, gt in targets:
        overlap = iou(boxes, [truth.anns[gt]["bbox"]], [0])
        overlap = np.asarray(overlap).ravel()
        qualifies = overlap >= 0.5
        same = (cats == c) & qualifies
        row = dict(image=images[p]["id"], category=c, gt=gt)
        for name, eligible in (("any", qualifies), ("same", same)):
            indices = np.flatnonzero(eligible)
            row[name + "_rank"] = (
                detections[indices[0]]["location"] if len(indices) else -1
            )
            row[name + "_score"] = scores[indices[0]] if len(indices) else -1
        row["filled"] = int(raw[p, -1, 4] >= np.float32(0.001))
        yield row


def replay(arm):
    # COCO greedy matching with 300 per category contains the exact first
    # 100 assignments. Store IDs at .50/.75 and TP/ignore flags at all ten.
    outputs = []
    opportunities = []
    for start in range(0, len(images), 100):
        block = images[start : start + 100]
        predictions = []
        for p, item in enumerate(block, start):
            rows = select(raw[p], arm)
            detections = restored(rows, item, categories)
            if arm == "returned":
                opportunities.extend(support(p, detections))
            predictions.extend(detections)
        metric = COCOeval(truth, truth.loadRes(predictions), "bbox")
        params = metric.params
        params.imgIds = [item["id"] for item in block]
        params.catIds = categories
        params.areaRng, params.areaRngLbl, params.maxDets = (
            params.areaRng[:1],
            ["all"],
            [300],
        )
        metric.evaluate()
        parts = []
        for record in metric.evalImgs:
            if record is None or not record["dtIds"]:
                continue
            p = positions[record["image_id"]]
            ids = record["dtIds"]
            ranks = [predictions[j - 1]["location"] for j in ids]
            labels = np.where(record["dtIgnore"], -1, record["dtMatches"]).astype(
                np.int32
            )
            parts.append(
                np.column_stack(
                    (np.full(len(ids), p), ranks, np.arange(len(ids)), labels.T)
                )
            )
        outputs.append(np.vstack(parts).astype(np.int32))
    result = np.vstack(outputs)
    if arm == "returned":
        events = np.load("audit.npz")["events"]
        base = events[events[:, 0] == 1][:, [1, 3, 5, 6]].astype(int)
        at_floor = raw[result[:, 0], result[:, 1], 4] >= np.float32(0.001)
        expected = result[(result[:, 2] < 100) & at_floor][:, [0, 1, 3, 8]]
        np.testing.assert_array_equal(expected, base)
        table("loss_support.csv", opportunities)
    np.save(arm + ".npy", result)
    print(arm, len(result), file=sys.stderr)


if __name__ == "__main__":
    with redirect_stdout(None):
        inputs = Path(sys.argv[1])
        seals = {
            name: sha
            for sha, name in (
                line.split()
                for line in (ROOT / "results/endpoints/inputs.sha256")
                .read_text()
                .splitlines()
            )
        }
        require(digest("val_nms.so") == seals["val_nms.so"], "NMS binary")
        require(digest("audit.npz") == CACHE, "Rebuild with upgrade_audit.py")
        require(digest(inputs / "manifest.json") == MANIFEST, "Manifest")
        manifest = json.loads((inputs / "manifest.json").read_text())
        annotations = inputs / "instances_val2017.json"
        require(digest(annotations) == manifest["annotations"], "Annotations")
        truth = COCO(str(annotations))
        images = manifest["images"]
        categories = sorted(truth.cats)
        positions = {item["id"]: p for p, item in enumerate(images)}
        raw = np.load("audit.npz")["raw"]
        high = np.loadtxt(
            OUT.parent / "endpoints/gt-0.15.csv", delimiter=",", skiprows=1, dtype=int
        )
        lost = {}
        for image, c, gt in high[(high[:, 3] >= 0) & (high[:, 13] < 0), :3]:
            lost.setdefault(positions[image], []).append((c, gt))
        OUT.mkdir(exist_ok=True)
        with get_context("fork").Pool(4) as pool:
            pool.map(replay, ARMS)
