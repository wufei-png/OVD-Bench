"""Competition before first argmax, paired VOC assignment and sealed loss labels."""

import numpy as np

from boundary_voc import match
from paired import require
from postprocess import nms
from val_score import restored, suppress

IOUS = {"50": 0.5, "75": 0.75}
CELLS = ("00", "01", "10", "11")
FLOOR = np.float32(0.15)


def decode(planes, item, competition):
    scores = planes[4 : 10 + int(competition)]
    labels = scores.argmax(0)
    top = scores.max(0)
    loc = np.flatnonzero(top >= FLOOR)
    rows = np.column_stack((loc, labels[loc], top[loc], planes[:4, loc].T)).astype(
        np.float32
    )
    kept, parent = suppress(rows)
    require(kept.tobytes() == nms(rows).tobytes(), "NMS mismatch")
    predictions = restored(kept, item, range(1, 8))
    rank = np.argsort(-rows[:, 2], kind="stable")
    result = dict(
        rank=loc[rank].tolist(),
        parent={str(loc[i]): int(loc[p]) for i, p in enumerate(parent) if p >= 0},
        kept=[row.tobytes().hex() for row in kept],
        restored=predictions,
    )
    for group in ("old", "new"):
        detections = [
            p for p in predictions if (p["category_id"] == 7) == (group == "new")
        ]
        targets = [g for g in item["gt"] if (g["category"] == 7) == (group == "new")]
        result[group] = {}
        for key, threshold in IOUS.items():
            hits, fp = match(detections, targets, threshold)
            result[group][key] = dict(hits={str(g): v for g, v in hits.items()}, fp=fp)
    return result


def predict(cells):
    result = {}
    for key in IOUS:
        old = cells["00"]["old"][key]["hits"]
        replay = cells["01"]["old"][key]["hits"]
        require(old.keys() == replay.keys(), "GT mismatch")
        result[key] = {g: int(replay[g] < 0) for g, loc in old.items() if loc >= 0}
    return result


def evaluate(planes, item, fusion):
    cells = {f"{fusion}{c}": decode(planes, item, c) for c in (0, 1)}
    result = dict(cells=cells)
    if not fusion:
        result["forecast"] = predict(cells)
    return result
