"""Offline signed decomposition of the three stride-16 score traces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from check_generations import MANIFEST, ranked_keys
from open_runtime import ranked_rows
from paired import digest, hashed, require, table, write_json
from score_trace import SAMPLES
from vocabulary import COCO


def sigmoid(values):
    return np.exp(-np.logaddexp(0.0, -values))


def decompose(data, head):
    scale = np.exp(head["log_scale"])
    source, hybrid, target = (
        data[key].astype(float) for key in ("native_visual", "hybrid", "cuda_visual")
    )
    original, exported = (
        data[key].astype(float) for key in ("native_text", "cuda_text")
    )
    native, cuda = (data[key].astype(float) for key in ("native_logits", "cuda_logits"))
    first = scale * (original @ source) + head["bias"]
    last = scale * (exported @ target) + head["bias"]
    terms = dict(
        input_feature=scale * (original @ (hybrid - source)),
        projection=scale * (original @ (target - hybrid)),
        text=scale * ((exported - original) @ target),
        arithmetic=(cuda - last) - (native - first),
    )
    np.testing.assert_allclose(sum(terms.values()), cuda - native, rtol=0, atol=1e-11)
    return terms, first - native, last - cuda


def matching(data, item, truth, cutoff):
    from contextlib import redirect_stdout
    from io import StringIO
    from val_score import evaluate, restored

    categories = sorted(truth.getCatIds())
    label = int(data["label"])
    number = item["id"]
    category = categories[label]
    report = {}
    for side, order in (("native", "native_ranked"), ("exported", "ranked")):
        ranks = data[order]
        keys = ranked_keys(data[side], ranks)
        position = keys.index((int(data["anchor"]), label))
        rows = ranked_rows(ranks, 80, cutoff)
        if position >= len(rows):
            report[side] = None
            continue
        predictions = restored(rows, item, categories)
        with redirect_stdout(StringIO()):
            metric = evaluate(truth, [number], categories, predictions)
        record = next(
            entry
            for entry in metric.evalImgs
            if entry and entry["category_id"] == category
        )
        indices = [metric.cocoDt.anns[key]["location"] for key in record["dtIds"]]
        index = indices.index(position)
        require(not record["dtIgnore"][:, index].any(), "Ignored peak")
        overlaps = metric.ious[number, category]
        best = overlaps[index].argmax()
        annotation = metric._gts[number, category][best]["id"]
        matches = record["dtMatches"]
        holders = []
        for matched in matches:
            owners = np.flatnonzero(matched == annotation)
            holders.append(indices[owners[0]] + 1 if len(owners) else None)
        report[side] = dict(
            rank=position + 1,
            category=category,
            best_gt=int(annotation),
            iou=float(overlaps[index, best]),
            owner_rank=holders,
            hits=[
                round(float(value), 2)
                for value, matched in zip(
                    metric.params.iouThrs, matches[:, index], strict=True
                )
                if matched
            ],
        )
    return report


def analyze(data, head):
    label, anchor = int(data["label"]), int(data["anchor"])
    row, column = divmod(anchor - 25600, 80)
    require(0 <= row < 80, "Not stride 16")
    before, after = (
        data[key][4:, anchor].astype(float) for key in ("native", "exported")
    )
    native, cuda = (data[key].astype(float) for key in ("native_logits", "cuda_logits"))
    terms, first, last = decompose(data, head)
    high = (before > 1e-4) | (after > 1e-4)
    delta = after - before
    drift = cuda - native
    predicted = sigmoid(cuda) - sigmoid(native)

    def maximum(values):
        return float(np.max(np.abs(values)))

    neck_diff = data["cuda_neck"] - data["native_neck"]
    result = dict(
        anchor=anchor,
        label=label,
        name=COCO[label],
        row=row,
        column=column,
        native=float(before[label]),
        exported=float(after[label]),
        error=float(delta[label]),
        active=int(high.sum()),
        up=int((delta[high] > 0).sum()),
        down=int((delta[high] < 0).sum()),
        over=int((abs(delta) > 1e-4).sum()),
        logit_up=int((drift > 0).sum()),
        logit_down=int((drift < 0).sum()),
        neck_max=maximum(neck_diff),
        neck_local=maximum(neck_diff[0, :, row, column]),
        visual_max=maximum(data["cuda_visual"] - data["native_visual"]),
        reprta_max=maximum(data["cuda_reprta"] - data["native_reprta"]),
        text_max=maximum(data["cuda_text"] - data["native_text"]),
        native_logit=float(native[label]),
        cuda_logit=float(cuda[label]),
        logit_delta=float(drift[label]),
        logit_reconstruction_max=max(maximum(first), maximum(last)),
        sigmoid_reconstruction_max=max(
            maximum(sigmoid(native) - before), maximum(sigmoid(cuda) - after)
        ),
        sigmoid_delta=float(predicted[label]),
        slope=float(before[label] * (1 - before[label])),
        **{key: float(value[label]) for key, value in terms.items()},
    )
    arrays = dict(
        native=before,
        exported=after,
        native_logit=native,
        cuda_logit=cuda,
        **terms,
        sigmoid_delta=predicted,
    )
    channels = [
        dict(label=index, **{key: float(value[index]) for key, value in arrays.items()})
        for index in range(80)
    ]
    return result, channels


def review(folder, output):
    from pycocotools.coco import COCO as GroundTruth

    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    require(
        digest("cases.csv")
        == "c4993a6074209e513d69e8510233002f6e11de5e068c300740028679b655399c",
        "Holdout records",
    )
    require(digest("instances_val2017.json") == manifest["annotations"], "Annotations")
    items = {item["id"]: item for item in manifest["images"]}
    truth = GroundTruth("instances_val2017.json")
    head = json.loads((folder / "head.json").read_text())
    with open("cases.csv") as source:
        cases = {
            int(row["image"]): row
            for row in csv.DictReader(source)
            if row["tag"] == "yoloe26" and row["case"] == "all"
        }
    require(
        tuple(
            sorted(
                cases, key=lambda number: float(cases[number]["score"]), reverse=True
            )[:3]
        )
        == SAMPLES,
        "Sample order",
    )
    peaks = []
    channels = []
    matches = {}
    for number in SAMPLES:
        path = folder / f"{number}.npz"
        with np.load(path) as archive:
            data = dict(archive)
        entry = cases[number]
        result, rows = analyze(data, head)
        require(
            hashed(data["ranked"]) == entry["output"]
            and abs(result["error"]) == float(entry["score"])
            and result["label"] == int(entry["score_channel"])
            and result["anchor"] == int(entry["score_anchor"]),
            "Archived peak",
        )
        peaks.append(dict(image=number, **result, trace=digest(path)))
        channels.extend(dict(image=number, **row) for row in rows)
        matches[number] = {
            str(cutoff): matching(data, items[number], truth, cutoff)
            for cutoff in (0.15, 0.001)
        }
    output.mkdir(parents=True, exist_ok=True)
    table(output / "peaks.csv", peaks)
    table(output / "channels.csv", channels)
    write_json(output / "matches.json", matches)
    write_json(output / "head.json", head)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.folder, args.output)
