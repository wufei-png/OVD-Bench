"""Replay sealed v1.18 winners, including matched block edges and sparse COCO IDs."""

import argparse
import json
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from attention import BLOCKS
from mask_export import SUBSETS
from padding_study import CHANNEL_IDS, attribution, diagnostic_images
from paired import LOCATIONS, assignment, digest, replay, require, table, write_json
from paired_cross import CASES, GROUP, ledger
from val_score import Pool, restored, suppress
from val_stats import weights
from val_trace import inspect

ENDS = ("0000", "1111")
IOUS = (0.5, 0.75)


def pairs(names):
    for left in ("mask", "repeat", "exact"):
        for right in names:
            if right not in (left, "mask") and not (
                left == "exact" and right == "repeat"
            ):
                yield left, right


def verify(run, phase, items):
    seal = json.loads((run / f"{phase}.json").read_text())
    require(seal["identity"] == digest(run / "identity.json"), "Run identity")
    require(seal["ids"] == [item["id"] for item in items], "Image order")
    for name, sha in seal["files"].items():
        require(digest(run / name) == sha, name)
    return seal


def record(run, phase, number, names):
    with np.load(run / phase / f"{number}.npz") as data:
        require(
            data["id"].item() == number and data["names"].tolist() == list(names),
            number,
        )
        dense, labels = data["dense"], data["labels"]
        require(
            dense.shape == (len(names), 5, LOCATIONS)
            and dense.dtype == np.float32
            and np.isfinite(dense).all(),
            number,
        )
        require(
            labels.shape == (len(names), LOCATIONS)
            and labels.dtype == np.uint8
            and labels.max() < (1 if phase == "A" else 5),
            number,
        )
        return dense, labels


def bridge(truth, items, predictions, archive):
    ids = [item["id"] for item in items]
    for key, case in zip(ENDS, CASES, strict=True):
        pool = Pool(truth, ids, [1])
        with redirect_stdout(None):
            pool.add(ids, predictions[key])
            pool.finish()
        hits, fp = ledger(archive, GROUP + "-" + case)
        expected = {
            tuple(row[:3]): row[3:].tolist() for row in hits if row[0] in pool.seen
        }
        negatives = {
            tuple(row[:2]): row[2:].tolist() for row in fp if row[0] in pool.seen
        }
        require(pool.ledger == expected, f"{case} GT drift")
        require(
            {pair: values for pair, values in pool.false.items() if any(values)}
            == negatives,
            f"{case} FP drift",
        )


def cube(truth, run, sample, archive, output):
    edges, objects, faces = [], [], []
    ids = [item["id"] for item in sample]
    pools = {key: Pool(truth, ids, [1]) for key in SUBSETS}
    predictions = defaultdict(list)
    for item in sample:
        dense, labels = record(run, "A", item["id"], SUBSETS)
        for index, key in enumerate(SUBSETS):
            kept = suppress(replay(dense[index], labels[index]))[0]
            predictions[key].extend(restored(kept, item, [1]))
    bridge(truth, sample, predictions, archive)
    for key, pool in pools.items():
        pool.add(ids, predictions[key])
        pool.finish()
    by_image = {item["id"]: item for item in sample}
    previous = None
    for target in sorted(pools["0000"].ledger):
        number, category, annotation = target
        for column, iou in enumerate(IOUS):
            locations = {
                key: pool.ledger[target][column] for key, pool in pools.items()
            }
            hits = {key: int(location >= 0) for key, location in locations.items()}
            status = attribution(hits)
            event = dict(image=number, annotation=annotation, iou=iou)
            objects.append(
                dict(
                    **event,
                    **{"loc_" + key: value for key, value in locations.items()},
                    minimal=" ".join(status["minimal"]),
                    reversals=len(status["reversals"]),
                    interactions=len(status["interactions"]),
                )
            )
            if len(set(hits.values())) == 1:
                continue
            if number != previous:
                dense, labels = record(run, "A", number, SUBSETS)
                previous = number
            for (base, block), sign in status["edges"].items():
                if not sign:
                    continue
                toggle = SUBSETS[int(base, 2) | (8 >> BLOCKS.index(block))]
                location = max(locations[base], locations[toggle])
                edge = dict(
                    **event,
                    base=base,
                    block=block,
                    sign=sign,
                    location=location,
                    reversal=int((base, block) in status["reversals"]),
                )
                for side, key in enumerate((base, toggle)):
                    index = int(key, 2)
                    details, stage = inspect(
                        (number, dense[index], labels[index], None, None),
                        location,
                        by_image[number],
                        category,
                        truth.anns[annotation],
                        iou,
                        0.15,
                        truth,
                        None,
                    )
                    require((stage == "hit") == bool(hits[key]), "Edge replay")
                    edge[f"stage{side}"] = stage
                    for field in (
                        "score",
                        "rank",
                        "suppressor",
                        "category_rank",
                        "iou",
                        "assigned",
                    ):
                        edge[f"{field}{side}"] = details[field]
                edges.append(edge)
            for (base, first, second), delta in status["interactions"].items():
                start = int(base, 2)
                one, two = (8 >> BLOCKS.index(block) for block in (first, second))
                indices = [start, start | one, start | two, start | one | two]
                location = next(
                    locations[SUBSETS[pos]] for pos in indices if hits[SUBSETS[pos]]
                )
                values = dense[indices, :, location].astype(np.float64)
                contrast = values[3] - values[2] - values[1] + values[0]
                faces.append(
                    dict(
                        **event,
                        base=base,
                        first=first,
                        second=second,
                        delta=delta,
                        location=location,
                        score=contrast[4],
                        max_box=abs(contrast[:4]).max(),
                    )
                )
    for column, iou in enumerate(IOUS):
        selected = [row for row in objects if row["iou"] == iou]
        direction = [
            int(row["loc_1111"] >= 0) - int(row["loc_0000"] >= 0) for row in selected
        ]
        require(
            (direction.count(-1), direction.count(1)) == ((51, 45), (49, 41))[column],
            "Endpoint counts",
        )
    table(output / "objects.csv", objects)
    table(output / "edges.csv", edges)
    if faces:
        table(output / "faces.csv", faces)


def vocabulary(truth, run, images, names, output):
    ids = [item["id"] for item in images]
    pools = {}
    for name in names:
        for floor, limit in ((0.15, 5000), (0.001, 5000), (0.001, 256), (0.0001, 256)):
            pools[name, floor, limit] = Pool(truth, ids[:limit], sorted(CHANNEL_IDS))
    for start in range(0, len(images), 100):
        predictions = defaultdict(list)
        for index, item in enumerate(images[start : start + 100], start):
            dense, labels = record(run, "B", item["id"], names)
            for pos, name in enumerate(names):
                for floor in (0.15, 0.001, 0.0001) if index < 256 else (0.15, 0.001):
                    kept = suppress(replay(dense[pos], labels[pos], floor))[0]
                    rows = restored(kept, item, CHANNEL_IDS)
                    if floor != 0.0001:
                        predictions[name, floor, 5000].extend(rows)
                    if index < 256 and floor != 0.15:
                        predictions[name, floor, 256].extend(
                            [row.copy() for row in rows]
                        )
        for key, pool in pools.items():
            numbers = ids[start : min(start + 100, key[2])]
            if numbers:
                pool.add(numbers, predictions[key])
    metrics = []
    for (name, floor, limit), pool in pools.items():
        result = pool.finish()
        if limit == 5000:
            require(len(pool.ledger) == 15585, "K=5 eligibility")
        metrics.append(
            dict(
                name=name,
                cutoff=floor,
                images=limit,
                eligible=len(pool.ledger),
                **result,
            )
        )
        pool.save(run / f"{name}-{floor}-{limit}.npz", False)
    table(output / "ap.csv", metrics)
    return {name: pools[name, 0.15, 5000] for name in names}


def counts(images, pools, output):
    positions = {item["id"]: index for index, item in enumerate(images)}
    keys = sorted(pools["mask"].ledger)
    values = {
        name: np.array([pool.ledger[key] for key in keys])
        for name, pool in pools.items()
    }
    image_index = np.array([positions[key[0]] for key in keys])
    classes = np.array([key[1] for key in keys])
    draws = weights(len(images), 1, 10000, 11801)
    rows, events = [], []
    for category in (0, *CHANNEL_IDS):
        eligible = (classes == category) if category else np.ones(len(keys), bool)

        def cluster(mask):
            return np.bincount(image_index[mask], minlength=len(images))

        denominator = draws @ cluster(eligible)
        for left, right in pairs(pools):
            for column, iou in enumerate(IOUS):
                before, after = values[left][:, column], values[right][:, column]
                hit, found = before >= 0, after >= 0
                row = dict(
                    reference=left,
                    variant=right,
                    category=category,
                    iou=iou,
                    eligible=int(eligible.sum()),
                    both=int((eligible & hit & found).sum()),
                    neither=int((eligible & ~hit & ~found).sum()),
                    replaced=int((eligible & hit & found & (before != after)).sum()),
                )
                for side, name in enumerate((left, right)):
                    row[f"fp{side}"] = sum(
                        value[column]
                        for (_, label), value in pools[name].false.items()
                        if not category or category == label
                    )
                row["delta_fp"] = row["fp1"] - row["fp0"]
                for label, mask in (
                    ("lost", eligible & hit & ~found),
                    ("gained", eligible & ~hit & found),
                ):
                    by_image = cluster(mask)
                    row[label] = int(mask.sum())
                    row[label + "_images"] = int(np.count_nonzero(by_image))
                    row[label + "_rate"] = row[label] / row["eligible"]
                    if by_image.any():
                        ratios = (draws @ by_image) / denominator
                        row[label + "_low"], row[label + "_high"] = np.quantile(
                            ratios, [0.025, 0.975]
                        )
                    else:
                        row[label + "_low"] = row[label + "_high"] = None
                    if not category:
                        for pos in np.flatnonzero(mask):
                            number, target, annotation = keys[pos]
                            events.append(
                                dict(
                                    reference=left,
                                    variant=right,
                                    image=number,
                                    category=target,
                                    annotation=annotation,
                                    iou=iou,
                                    transition=label,
                                    before=before[pos],
                                    after=after[pos],
                                )
                            )
                tp = row["both"] + row["lost"]
                row["conditional_loss"] = row["lost"] / tp if tp else None
                row["gt_identical"] = row["lost"] + row["gained"] + row["replaced"] == 0
                rows.append(row)
    table(output / "counts.csv", rows)
    if events:
        table(output / "events.csv", events)


def analyze(run, phase, archive):
    images = assignment(archive)
    sample = diagnostic_images(images) if phase == "A" else images
    seal = verify(run, phase, sample)
    output = run / ("report-" + phase)
    output.mkdir(exist_ok=True)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
        if phase == "A":
            cube(truth, run, sample, archive, output)
        else:
            pools = vocabulary(truth, run, images, seal["names"], output)
            counts(images, pools, output)
    write_json(
        run / f"{phase}.done",
        {path.name: digest(path) for path in output.glob("*.csv")},
    )
    print("Validated", phase, len(sample), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("phase", choices=("A", "B"))
    args = parser.parse_args()
    analyze(args.run, args.phase, args.archive)
