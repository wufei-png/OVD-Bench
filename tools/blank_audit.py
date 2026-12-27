"""Direct unsharded replay of the four D64 arms and public score vectors."""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from blank_report import FIELDS, rows
from blank_run import ARMS
from empty_replay import FLOORS, IOU, decode, evaluate_image
from padding_study import CHANNEL_IDS
from paired import assignment, digest, hashed, replay, require, winners
from postprocess import nms
from val_score import evaluate, metrics, restored


def routing(items, collection, targets, truth):
    """Post hoc decoder swaps for the 35 different-location recoveries."""
    originals = {
        (int(row["image"]), int(row["category"]), int(row["annotation"])): int(
            row["loc_0000"]
        )
        for row in targets
        if row["iou"] == "0.5"
        and row["floor"] == "0.15"
        and int(row["loc_0000"]) >= 0 > int(row["loc_1111"])
    }
    pairs = defaultdict(dict)
    for row in targets:
        if row["iou"] != "0.5" or row["floor"] != "0.001":
            continue
        number, category, target = (
            int(row[key]) for key in ("image", "category", "annotation")
        )
        original = originals.get((number, category, target))
        replacement = int(row["loc_1111"])
        if original is not None and replacement >= 0 and replacement != original:
            pairs[number][category, target] = original, replacement
    require(sum(map(len, pairs.values())) == 35, "Recovery cohort")
    counts = defaultdict(Counter)
    for item in items:
        number = item["id"]
        if number not in pairs:
            continue
        planes = np.load(collection / f"{number}.npy")
        views = {arm: winners(raw, 5) for arm, raw in zip(ARMS, planes, strict=True)}
        for left in ("0000", "1000"):
            for code in ("00100", "11011", "10100", "00010", "11101"):
                candidates, parents, kept = decode(
                    (views[left], views["1111"]), 0.001, code
                )
                matches = evaluate_image(truth, item, kept)[0]
                suppressed = {
                    int(candidates[index, 0]): int(candidates[parent, 0])
                    for index, parent in enumerate(parents)
                    if parent >= 0
                }
                for key, (original, replacement) in pairs[number].items():
                    location = matches[key][0]
                    if location == replacement:
                        event = (
                            "takeover"
                            if suppressed.get(original) == location
                            else "replacement"
                        )
                    elif location == original:
                        event = "original"
                    else:
                        event = "miss" if location < 0 else "third"
                    counts[f"{left}->1111/{code}"][event] += 1
                    if left == "1000" and key == (1, 487901):
                        require(
                            event == ("takeover" if code[2] == "1" else "original"),
                            "Ranking reversal on 384666",
                        )
    return counts


def audit(archive, collection, output):
    items = assignment(archive, pilot=True)
    evidence = json.loads((output / "evidence.json").read_text())
    seal = collection / "seal.json"
    require(digest(seal) == evidence["seal"], "Sealed input")
    files = json.loads(seal.read_text())["files"]
    require(digest(output / "bridge.csv") == files["bridge.csv"], "Signed hashes")
    hashes = {
        (int(row["image"]), row["arm"]): row["active"]
        for row in rows(output / "bridge.csv")
    }
    targets = rows(output / "objects.csv")
    predictions = rows(output / "candidates.csv")
    summary = rows(output / "metrics.csv")
    truth = COCO("instances_val2017.json")
    extra_fp = Counter()
    for arm in ARMS:
        planes = {}
        for item in items:
            number = item["id"]
            raw = np.load(collection / f"{number}.npy")[ARMS.index(arm)]
            require(hashed(raw) == hashes.pop((number, arm)), "Active hash")
            planes[number] = raw
        for row in predictions:
            if row["arm"] == arm:
                vector = planes[int(row["image"])][:, int(row["location"])]
                require(
                    vector.tobytes()
                    == np.array([row[field] for field in FIELDS], np.float32).tobytes(),
                    "Candidate bytes",
                )
        for floor in FLOORS:
            detections = []
            for item in items:
                raw = planes[item["id"]]
                labels = np.argmax(raw[4:], axis=0)
                dense = np.vstack([raw[:4], raw[4 + labels, np.arange(raw.shape[1])]])
                selected = nms(replay(dense, labels, floor))
                detections.extend(restored(selected, item, CHANNEL_IDS))
            metric = evaluate(truth, list(planes), sorted(CHANNEL_IDS), detections)
            scores = metrics(metric)
            for column, iou in zip((0, 5), IOU, strict=True):
                expected = {
                    (
                        int(row["image"]),
                        int(row["category"]),
                        int(row["annotation"]),
                    ): int(row["loc_" + arm])
                    for row in targets
                    if float(row["floor"]) == floor and float(row["iou"]) == iou
                }
                errors = 0
                for record in metric.evalImgs:
                    if record is None:
                        continue
                    unmatched = int(
                        (
                            (record["dtMatches"][column] == 0)
                            & ~record["dtIgnore"][column]
                        ).sum()
                    )
                    errors += unmatched
                    if floor == 0.001 and column == 0 and arm in ("1000", "1111"):
                        key = f"{record['image_id']}/{record['category_id']}"
                        extra_fp[key] += unmatched if arm == "1111" else -unmatched
                    for index, target in enumerate(record["gtIds"]):
                        if record["gtIgnore"][index]:
                            continue
                        detected = record["gtMatches"][column, index]
                        location = (
                            metric.cocoDt.anns[int(detected)]["location"]
                            if detected
                            else -1
                        )
                        require(
                            expected.pop(
                                (record["image_id"], record["category_id"], target)
                            )
                            == location,
                            "Match",
                        )
                (entry,) = [
                    row
                    for row in summary
                    if row["arm"] == arm
                    and float(row["floor"]) == floor
                    and float(row["iou"]) == iou
                ]
                require(not expected and errors == int(entry["fp"]), "Coverage and FP")
                require(
                    all(
                        abs(float(entry[key]) - value) < 1e-6
                        for key, value in scores.items()
                    ),
                    "Metrics",
                )
    require(not hashes, "Arm coverage")
    return {
        "low_fp_delta_1111_minus_1000": {
            key: delta for key, delta in extra_fp.items() if delta
        },
        "routing": routing(items, collection, targets, truth),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "collection", "output"):
        parser.add_argument(name, type=Path)
    with redirect_stdout(None):
        counts = audit(**vars(parser.parse_args()))
    print("Verified D64 candidate bytes, GT locations, FP and aggregate metrics.")
    print(json.dumps(counts, sort_keys=True, indent=2))
