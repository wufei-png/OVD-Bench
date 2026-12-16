"""Evaluate the confidence-limited, active-class subset with COCO box metrics."""

import argparse
import contextlib
import csv
from pathlib import Path
import sys

import numpy as np
from vocabulary import K, IDS, LABELS
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from postprocess import corners, nms


def ground_truth(args, samples):
    gt = COCO()
    items, annotations = [], []
    for name in samples:
        label = args.labels / (name + ".txt")
        if not label.exists():
            print(f"Skipping unlabeled image {name} in AP", file=sys.stderr)
            continue
        with Image.open(args.images / (name + ".jpg")) as im:
            w, h = im.size
        items.append(dict(id=int(name), width=w, height=h))
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            category, x, y, bw, bh = map(float, line.split())
            if int(category) not in IDS:
                continue
            box = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=int(name),
                    category_id=IDS.index(int(category)) + 1,
                    bbox=box,
                    area=box[2] * box[3],
                    iscrowd=0,
                )
            )
    if not items or not annotations:
        raise ValueError("No matching annotations")
    gt.dataset = dict(
        info={},
        images=items,
        annotations=annotations,
        categories=[dict(id=i + 1, name=LABELS[i]) for i in range(K)],
    )
    print(
        f"{len(items)} labeled images, {len(set(a['category_id'] for a in annotations))} represented classes, {len(annotations)} boxes"
    )
    gt.createIndex()
    return gt


def boxes_for_image(rows, image):
    w, h = image["width"], image["height"]
    dw, dh = [round(1280 * n / max(w, h)) for n in (w, h)]
    boxes = corners(rows).astype(np.float64)
    boxes -= [((1280 - dw) // 2), ((1280 - dh) // 2)] * 2
    boxes *= [w / dw, h / dh] * 2
    boxes = np.clip(boxes, 0, [w, h, w, h])
    boxes[:, 2:] -= boxes[:, :2]
    return [
        dict(
            image_id=image["id"],
            category_id=int(row[1]) + 1,
            bbox=box.tolist(),
            score=float(row[2]),
        )
        for row, box in zip(rows, boxes)
        if min(box[2:]) > 0
    ]


def evaluate(gt, rows):
    detections = []
    for name, array in rows.items():
        if int(name) in gt.imgs:
            detections.extend(boxes_for_image(array, gt.imgs[int(name)]))
    metric = COCOeval(gt, gt.loadRes(detections), "bbox")
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    return metric.stats[:3]


def compare_candidates(baseline, test):
    missing = added = near = matched = 0
    for sample, raw in baseline.items():
        a, b = [
            {tuple(row[:2]): row[2] for row in rows} for rows in (raw, test[sample])
        ]
        missing += len(a.keys() - b.keys())
        added += len(b.keys() - a.keys())
        near += sum(a[k] < np.float32(0.16) for k in a.keys() - b.keys())
        near += sum(b[k] < np.float32(0.16) for k in b.keys() - a.keys())
        ref, candidate = nms(raw), nms(test[sample])
        boxes = corners(ref)
        used = np.zeros(len(ref), dtype=bool)
        for row, box in zip(candidate, corners(candidate)):
            if not len(ref):
                break
            intersection = np.prod(
                np.maximum(
                    0,
                    np.minimum(boxes[:, 2:], box[2:])
                    - np.maximum(boxes[:, :2], box[:2]),
                ),
                axis=1,
            )
            union = (
                np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
                + np.prod(box[2:] - box[:2])
                - intersection
            )
            iou = intersection / np.maximum(union, 1e-9)
            iou[used | (ref[:, 1] != row[1])] = 0
            i = iou.argmax()
            if iou[i] >= 0.5:
                used[i] = True
                matched += 1
    return missing, added, near, matched


def main(args):
    archive = np.load(args.data)
    names = sorted({key.split("_")[0] for key in archive.files})
    samples = sorted({key.split("_")[1] for key in archive.files})
    if len(samples) != 128 or "ort32" not in names:
        raise ValueError("Expected 128 samples and ort32 as the reference")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "variant",
            "pre_nms",
            "post_nms",
            "same_candidate_ids_images",
            "same_post_nms_ids_images",
            "ap",
            "ap50",
            "ap75",
            "lost",
            "added",
            "near_cutoff",
            "matched_iou50",
        ]
    )
    with contextlib.redirect_stdout(sys.stderr):
        gt = ground_truth(args, samples)

    def ids(rows):
        return set(map(tuple, rows[:, :2]))

    ref = {s: archive["ort32_" + s] for s in samples}
    for key in names:
        before = {s: archive[key + "_" + s] for s in samples}
        after = {s: nms(array) for s, array in before.items()}
        with contextlib.redirect_stdout(sys.stderr):
            metrics = evaluate(gt, after)
        writer.writerow(
            [
                key,
                sum(map(len, before.values())),
                sum(map(len, after.values())),
                sum(ids(before[s]) == ids(ref[s]) for s in samples),
                sum(ids(after[s]) == ids(nms(ref[s])) for s in samples),
                *(round(100 * x, 5) for x in metrics),
                *compare_candidates(ref, before),
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    parser.add_argument("--data", type=Path, default=Path("candidates.npz"))
    main(parser.parse_args())
