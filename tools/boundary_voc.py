"""Fixed VOC matching contract for the boundary experiment."""

import numpy as np

from paired import require
from postprocess import nms
from val_score import restored, suppress

CATEGORIES = tuple(range(1, 7))


def match(predictions, targets, threshold):
    hits = {g["id"]: -1 for g in targets if not g["difficult"]}
    assigned = set()
    counts = {}
    fp = 0
    for row in predictions:
        category = row["category_id"]
        counts[category] = counts.get(category, 0) + 1
        if counts[category] > 100:
            continue
        left, top, width, height = row["bbox"]
        winner = None
        best = threshold
        for gt in sorted(targets, key=lambda g: g["difficult"]):
            if gt["id"] in assigned or gt["category"] != category:
                continue
            if winner and not winner["difficult"] and gt["difficult"]:
                break
            x, y, r, b = gt["box"]
            intersection = max(0, min(left + width, r) - max(left, x)) * max(
                0, min(top + height, b) - max(top, y)
            )
            iou = intersection / (width * height + (r - x) * (b - y) - intersection)
            if iou >= best:
                best = iou
                winner = gt
        if winner is None:
            fp += 1
        else:
            assigned.add(winner["id"])
            if not winner["difficult"]:
                hits[winner["id"]] = row["location"]
    return hits, fp


def decode(planes, indices, item):
    labels = planes[4:].argmax(0)
    scores = planes[4:].max(0)
    accepted = scores >= np.float32(0.15)
    rows = np.column_stack((indices, labels, scores, planes[:4].T))[accepted].astype(
        np.float32
    )
    kept, parent = suppress(rows)
    require(np.array_equal(kept, nms(rows)), "NMS mismatch")
    predictions = restored(kept, item, CATEGORIES)
    return dict(
        rank=rows[np.argsort(-rows[:, 2], kind="stable"), :2].astype(int).tolist(),
        parent={
            int(rows[i, 0]): int(rows[j, 0]) for i, j in enumerate(parent) if j >= 0
        },
        kept=kept[:, :2].astype(int).tolist(),
        records={int(r[0]): r.tobytes() for r in kept},
        restored=[d["location"] for d in predictions],
        matches=[match(predictions, item["gt"], t) for t in (0.5, 0.75)],
    )
