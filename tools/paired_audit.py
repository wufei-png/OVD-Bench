"""Independent validation of sealed data, official direct AP and GT transitions."""

import argparse
import csv
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from paired import (
    SETTINGS,
    assignment,
    digest,
    groups,
    require,
    shards,
    table,
    verify_shard,
)
from quality import boxes_for_image


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def direct(truth, setting, items, run, pilot):
    predictions = []
    categories = sorted(truth.cats)[: setting.active]
    for start, block in shards(items):
        filename = setting.case + ".npz"
        with np.load(run / setting.group / str(start) / filename) as source:
            require(source["ids"].tolist() == [item["id"] for item in block], filename)
            require(len(source["raw"]) == len(block), filename)
            if start == 0:
                with np.load(pilot / setting.group / "0" / filename) as baseline:
                    require(
                        np.array_equal(source["raw"][:64], baseline["raw"]),
                        setting.name,
                    )
            rows, ends = source["kept"], source["ends"]
            require(
                ends[0] == 0
                and ends[-1] == len(rows)
                and len(ends) == len(block) + 1
                and (np.diff(ends) >= 0).all(),
                setting.name,
            )
            for index, item in enumerate(block):
                for prediction in boxes_for_image(
                    rows[ends[index] : ends[index + 1]], item
                ):
                    prediction["category_id"] = categories[
                        prediction["category_id"] - 1
                    ]
                    predictions.append(prediction)
    metric = COCOeval(truth, truth.loadRes(predictions), "bbox")
    metric.params.catIds = categories
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    deployed = next(
        row
        for row in json.loads((run / "scores" / (setting.name + ".json")).read_text())
        if row["scope"] == "main" and row["cutoff"] == 0.15
    )
    for field, position in (("ap", 0), ("ap50", 1), ("ap75", 2), ("ar100", 8)):
        require(
            abs(metric.stats[position] * 100 - deployed[field]) < 1e-6,
            (setting.name, field),
        )
    with np.load(run / "scores" / (setting.name + "-0.15.npz")) as stored:
        ledger = stored["matches"]
        negatives = stored["fp"]
    for column, threshold in enumerate((0, 5)):
        detected = set()
        false = Counter()
        for entry in metric.evalImgs:
            if entry is None or entry["aRng"] != metric.params.areaRng[0]:
                continue
            for annotation, match, ignored in zip(
                entry["gtIds"], entry["gtMatches"][threshold], entry["gtIgnore"]
            ):
                if match and not ignored:
                    detected.add(annotation)
            false[entry["image_id"], entry["category_id"]] += int(
                np.sum(
                    ~entry["dtIgnore"][threshold] & (entry["dtMatches"][threshold] == 0)
                )
            )
        require(detected == set(ledger[ledger[:, column + 3] >= 0, 2]), setting.name)
        require(
            +false
            == Counter(
                {
                    (row[0], row[1]): row[2 + column]
                    for row in negatives
                    if row[2 + column]
                }
            ),
            setting.name,
        )
    return dict(
        setting=setting.name,
        images=len(items),
        calls=len(items) // setting.batch,
        kept_valid=len(predictions),
        ap=metric.stats[0] * 100,
        gt=len(ledger),
    )


def validate(run, pilot, selected):
    items = assignment(run)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    rows = []
    for group in groups():
        name = group[0].group
        if selected and selected != name:
            continue
        folder = run / name
        require(
            {
                path.name
                for path in folder.iterdir()
                if path.is_dir() and ".partial-" not in path.name
            }
            == {str(start) for start, _ in shards(items)},
            name,
        )
        for start, block in shards(items):
            path = folder / str(start)
            verify_shard(path, run, block, [setting.case + ".npz" for setting in group])
            stamp = json.loads((path / "seal.json").read_text())
            require(stamp["attempts"] == 1 and stamp["start"] == start, path)
        for setting in group:
            for file, expected in json.loads(
                (run / "scores" / (setting.name + ".done")).read_text()
            ).items():
                require(digest(run / "scores" / file) == expected, file)
            with redirect_stdout(None):
                rows.append(direct(truth, setting, items, run, pilot))
            print(setting.name, flush=True)
        table(run / ("audit-" + name + ".csv"), rows[-len(group) :])
    if not selected:
        require(
            len(rows) == 50 and sum(row["calls"] for row in rows) == 222500, "Coverage"
        )
        table(run / "audit.csv", rows)


def check_tables(run):
    counts = read(run / "counts.csv")
    changes = read(run / "traces.csv")
    tally = Counter(
        (row["reference"], row["variant"], row["cutoff"], row["iou"], row["transition"])
        for row in changes
    )
    require(
        len(counts) == 454 and len(read(run / "agreement.csv")) == 58, "Table coverage"
    )
    for row in counts:
        key = tuple(row[field] for field in ("reference", "variant", "cutoff", "iou"))
        if row["category"] == "0":
            require(
                int(row["L"]) == tally.pop((*key, "loss"), 0)
                and int(row["G"]) == tally.pop((*key, "gain"), 0),
                key,
            )
        sets = []
        for setting in key[:2]:
            with np.load(
                run / "scores" / (setting + "-" + row["cutoff"] + ".npz")
            ) as source:
                pairs = source["matches"]
                fp = source["fp"]
            category = int(row["category"])
            if category:
                pairs = pairs[pairs[:, 1] == category]
                fp = fp[fp[:, 1] == category]
            column = int(row["iou"] == "0.75")
            require(int(row["fp" + str(len(sets))]) == fp[:, column + 2].sum(), key)
            sets.append(set(pairs[pairs[:, 3 + column] >= 0, 2]))
            require(len(pairs) == int(row["N"]), key)
        before, after = sets
        expected = [
            len(before & after),
            len(before - after),
            len(after - before),
            len(pairs) - len(before | after),
        ]
        require([int(row[field]) for field in "CLGM"] == expected, key)
    require(not tally, "Unexpected trace")
    ap = read(run / "scores" / "ap.csv")
    floor = []
    for setting in SETTINGS:
        results = {
            float(row["cutoff"]): row
            for row in ap
            if row["setting"] == setting and row["scope"] == "floor"
        }
        delta = {
            field: float(results[0.0001][field]) - float(results[0.001][field])
            for field in ("ap", "ar100")
        }
        with (
            np.load(run / "scores" / (setting + "-0.001-floor.npz")) as first,
            np.load(run / "scores" / (setting + "-0.0001-floor.npz")) as second,
        ):
            left, right = first["matches"], second["matches"]
            require(np.array_equal(left[:, :3], right[:, :3]), setting)
            new = ((left[:, 3:] < 0) & (right[:, 3:] >= 0)).sum(0)
        floor.append(
            dict(
                setting=setting,
                **delta,
                new50=new[0],
                new75=new[1],
                flag=int(new.any() or max(map(abs, delta.values())) >= 0.05),
            )
        )
    table(run / "floor.csv", floor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--group")
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    if args.tables:
        check_tables(args.run)
    else:
        validate(args.run, args.pilot, args.group)
