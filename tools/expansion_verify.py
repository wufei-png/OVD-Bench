"""Verify the public expansion ledgers and independently resample loss identities."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from expansion_inputs import PUBLIC
from expansion_report import summary
from paired import digest, require


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check_estimate(record, values):
    def compare(key, number):
        if np.isfinite(number):
            require(abs(float(record[key]) - number) < 1e-12, record)
        else:
            require(not record[key], record)

    compare("value", values[0])
    valid = values[1:][np.isfinite(values[1:])]
    require(len(valid) == int(record["valid"]), record)
    limits = np.quantile(valid, [0.025, 0.975]) if len(valid) else [np.nan, np.nan]
    compare("low", limits[0])
    compare("high", limits[1])


def check_losses(key, gt, image_rows, metrics, draws):
    """Use GT locations and direct sampled image indices instead of stored counts and weights."""
    n = len(image_rows)
    names = {row["image"]: i for i, row in enumerate(image_rows)}
    totals = np.zeros((n, 5), dtype=np.int64)
    identities = set()
    for row in gt:
        if row["iou"] != key:
            continue
        identity = row["image"], row["gt"]
        require(identity not in identities, identity)
        identities.add(identity)
        loc = row["locations"]
        pred, truth = loc["01"] < 0, loc["11"] < 0
        require(
            loc["00"] >= 0 and pred == row["prediction"] and truth == row["actual"],
            identity,
        )
        totals[names[row["image"]]] += (
            pred and truth,
            pred and not truth,
            not pred and truth,
            not pred and not truth,
            loc["10"] < 0,
        )
    fields = ("TP", "FP", "FN", "TN", "old_10_loss")
    for i, row in enumerate(image_rows):
        require(totals[i].tolist() == [row["counts"][k] for k in fields], row["image"])
    tp, fp, fn, tn, alone = [
        np.r_[col.sum(), col[draws].sum(axis=1)] for col in totals.T
    ]
    hits = tp + fp + fn + tn
    with np.errstate(invalid="ignore"):
        values = dict(
            TP=tp,
            FP=fp,
            FN=fn,
            TN=tn,
            N=hits,
            precision=tp / (tp + fp),
            recall=tp / (tp + fn),
            disagreement=(fp + fn) / hits,
            fusion_C1=(fn - fp) / hits,
            fusion_C0=alone / hits,
            interaction=(fn - fp - alone) / hits,
        )
    for name, data in values.items():
        check_estimate(metrics[key, name], data)


def verify():
    root = PUBLIC / "person01"
    pinned = json.loads((PUBLIC / "inputs.json").read_text())
    require(digest(PUBLIC / "sample.csv") == pinned["sample.csv"], "sample")
    sample = read_csv(PUBLIC / "sample.csv")
    ids = [r["image"] for r in sample]
    require(len(ids) == len(set(ids)) == 512, "population")
    rows = json.loads((root / "images.json").read_text())
    endpoints = read_csv(root / "endpoints.csv")
    require([e["image"] for e in endpoints] == ids, "endpoint order")
    for e in endpoints:
        for key in ("predicted", "actual", "exact"):
            e[key] = int(e[key])
    with tempfile.TemporaryDirectory() as work:
        summary(rows, endpoints, Path(work))
        require(
            digest(Path(work) / "blocks.json") == digest(root / "blocks.json"), "blocks"
        )
        # images.json sorts count keys, so regenerated metrics have a different row order.
        require(
            sorted((Path(work) / "metrics.csv").read_bytes().splitlines())
            == sorted((root / "metrics.csv").read_bytes().splitlines()),
            "metrics",
        )
    gt = list(map(json.loads, (root / "gt.jsonl").read_text().splitlines()))
    errors = list(map(json.loads, (root / "errors.jsonl").read_text().splitlines()))
    require(
        [
            (r["image"], r["gt"], r["iou"], r["locations"])
            for r in gt
            if r["prediction"] != r["actual"]
        ]
        == [(r["image"], r["gt"], r["iou"], r["matched"]) for r in errors],
        "error traces",
    )
    metrics = {
        (r["iou"], r["metric"]): r
        for r in read_csv(root / "metrics.csv")
        if r["stratum"] == "all"
    }
    competition = read_csv(root / "competition.csv")
    draws = np.random.default_rng(20261229).integers(512, size=(10000, 512))
    for key in ("50", "75"):
        subset = [r for r in rows if r["iou"] == key]
        require([r["image"] for r in subset] == ids, "image order")
        check_losses(key, gt, subset, metrics, draws)
        for f in ("0", "1"):
            contrast = [r for r in competition if r["fusion"] == f]
            require([r["image"] for r in contrast] == ids, "contrast order")
            for item, row, impact in zip(sample, subset, contrast, strict=True):
                require(
                    (item["old"], item["new"]) == (row["old"], row["new"]), "strata"
                )
                c = row["counts"]
                require(
                    int(impact["hits_" + key]) == c["old_" + f + "0_tp"],
                    "competition hits",
                )
                lost = int(impact["lost_" + key])
                if f == "0":
                    require(lost == c["old_01_loss"], "forecast losses")
                events = [
                    entry.split(":") for entry in impact["events"].split("|") if entry
                ]
                kept = [entry for entry in events if entry[2] != "suppressed"]
                require(
                    len(events) == int(impact["stolen"])
                    and len(kept) == int(impact["stolen_kept"]),
                    "competition rows",
                )
                hit_column = 2 if key == "50" else 3
                require(
                    sum(entry[hit_column] == "hit" for entry in kept)
                    == int(impact["stolen_hits_" + key]),
                    "competition dispositions",
                )
                require(
                    lost
                    == sum(
                        int(impact[k + "_loss_" + key])
                        for k in ("direct", "blocked", "rematched")
                    ),
                    "loss paths",
                )
                require(
                    lost - int(impact["gained_" + key])
                    == c["old_" + f + "0_tp"] - c["old_" + f + "1_tp"],
                    "TP delta",
                )
                require(
                    int(impact["kept"])
                    - int(impact["stolen_kept"])
                    - int(impact["blocked"])
                    + int(impact["released"])
                    == int(impact["remaining_kept"]),
                    "NMS delta",
                )
    print(
        "Verified 512 images, both IoUs, paired estimates, competition paths and error IDs."
    )


if __name__ == "__main__":
    verify()
