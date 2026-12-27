"""Offline v8s diagnostic replay from the eight dense tensors per sample."""

import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from check_generations import BOX_ATOL, MANIFEST, SCORE_ATOL
from paired import digest, hashed, replay, require, table, winners
from postprocess import nms

CONTROLS = [508917, 12062, 138550, 516318, 134034]

PAIRS = (
    ("native", "adapter"),
    ("adapter", "folded"),
    ("folded", "bridge"),
    ("adapter", "bridge"),
    ("adapter", "unfold"),
    ("unfold", "plain"),
    ("bridge", "plain"),
    ("plain", "cpu"),
    ("bridge", "cpu"),
    ("native", "cpu"),
    ("cpu", "cuda"),
    ("bridge", "cuda"),
    ("native", "cuda"),
)


def samples():
    require(digest("manifest.json") == MANIFEST, "Manifest")
    require(
        digest("cases.csv")
        == "f1ed0e1543b0e80a7275d3075a9d207e4f2e345f89b6a1894b6b189db15fe31d",
        "D64 records",
    )
    items = json.loads(Path("manifest.json").read_text())["images"][:64]
    with open("cases.csv") as source:
        records = {
            (int(row["image"]), row["case"]): row
            for row in csv.DictReader(source)
            if row["tag"] == "yoloe"
        }
    controls = [
        item["id"] for item in items if not records[item["id"], "all"]["failures"]
    ]
    require(len(controls) == 43 and controls[:5] == CONTROLS, "D64 split")
    for item in items:
        if item["id"] not in controls[5:]:
            for case in ("one", "all") if item["id"] == 41488 else ("all",):
                yield item, records[item["id"], case]


def detections(raw, item, truth, categories, cutoff):
    dense, labels = winners(raw, len(categories))
    candidates = replay(dense, labels, cutoff)
    final = nms(candidates)
    positions = {(int(row[0]), int(row[1])): row[2:] for row in final}
    matches, false = assignments(final, item, truth, categories)
    return dense[4] >= np.float32(cutoff), labels, positions, matches, false


def assignments(final, item, truth, categories):
    from val_score import evaluate, restored

    predictions = restored(final, item, categories)
    with redirect_stdout(StringIO()):
        metric = evaluate(truth, [item["id"]], categories, predictions)
    matches = [{}, {}]
    false = [set(), set()]
    for record in metric.evalImgs:
        if not record:
            continue
        locations = {
            key: metric.cocoDt.anns[key]["location"] for key in record["dtIds"]
        }
        for index, threshold in enumerate((0, 5)):
            for key, ignored, detection in zip(
                record["gtIds"],
                record["gtIgnore"],
                record["gtMatches"][threshold],
                strict=True,
            ):
                if not ignored:
                    matches[index][key] = locations[int(detection)] if detection else -1
            for key, ignored, annotation in zip(
                record["dtIds"],
                record["dtIgnore"][threshold],
                record["dtMatches"][threshold],
                strict=True,
            ):
                if not ignored and not annotation:
                    false[index].add((int(record["category_id"]), locations[key]))
    return matches, false


def difference(delta, left, right):
    active, labels, kept, matches, false = left
    other, classes, final, targets, extra = right
    union = active | other
    common = kept.keys() & final.keys()
    drift = np.array([abs(kept[key] - final[key]) for key in common])
    result = dict(
        box=float(delta[:4].max()),
        score=float(delta[4:].max()),
        box_over=int((delta[:4] > BOX_ATOL).any(axis=0).sum()),
        score_over=int((delta[4:] > SCORE_ATOL).sum()),
        union=int(union.sum()),
        membership=int((active ^ other).sum()),
        labels=int(((labels != classes) & union).sum()),
        union_box=float(delta[:4, union].max()) if union.any() else None,
        union_score=float(delta[4:, union].max()) if union.any() else None,
        common=len(common),
        lost=len(kept) - len(common),
        gained=len(final) - len(common),
        reordered=int(
            [key for key in kept if key in common]
            != [key for key in final if key in common]
        ),
        final_box=float(drift[:, 1:].max()) if common else None,
        final_score=float(drift[:, 0].max()) if common else None,
        gt=len(matches[0]),
    )
    for index, suffix in enumerate(("50", "75")):
        before, after = matches[index], targets[index]
        require(before.keys() == after.keys(), "GT mismatch")
        pairs = [(value, after[key]) for key, value in before.items()]
        result["tp" + suffix] = sum(first >= 0 for first, second in pairs)
        result["loss" + suffix] = sum(first >= 0 > second for first, second in pairs)
        result["gain" + suffix] = sum(first < 0 <= second for first, second in pairs)
        result["switch" + suffix] = sum(
            first >= 0 and second >= 0 and first != second for first, second in pairs
        )
        result["fp" + suffix] = len(false[index])
        result["fp_delta" + suffix] = len(false[index] ^ extra[index])
    return result


def review(output):
    from pycocotools.coco import COCO

    with redirect_stdout(StringIO()):
        truth = COCO("instances_val2017.json")
    with open(output / "hashes.csv") as source:
        hashes = list(csv.DictReader(source))
    rows = []
    for (item, record), expected in zip(samples(), hashes, strict=True):
        stem = f"{item['id']}-{record['case']}"
        require(expected.pop("sample") == stem, stem)
        with np.load(f"raw/{stem}.npz") as archive:
            values = dict(archive)
        require({key: hashed(value) for key, value in values.items()} == expected, stem)
        width = 1 if record["case"] == "one" else 80
        categories = sorted(truth.getCatIds())[:width]
        require(
            all(value.shape == (4 + width, 33600) for value in values.values()), stem
        )
        for cutoff in (0.001, 0.15):
            decisions = {
                key: detections(value, item, truth, categories, cutoff)
                for key, value in values.items()
            }
            for left, right in PAIRS:
                delta = abs(values[left] - values[right])
                rows.append(
                    dict(
                        image=item["id"],
                        width=width,
                        group="failed" if record["failures"] else "control",
                        pair=left + "-" + right,
                        cutoff=cutoff,
                        **difference(delta, decisions[left], decisions[right]),
                    )
                )
    table(output / "contrasts.csv", rows)


if __name__ == "__main__":
    review(Path("drift"))
