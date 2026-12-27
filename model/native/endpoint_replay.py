"""Recover IoU .50 score prefixes from sealed .15 detections on CPU."""

import argparse
import csv
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from check_generations import MANIFEST
from paired import ROOT, digest, require, table
from val_score import evaluate, restored

PUBLIC = ROOT / "results" / "endpoints"


def recover(folder, output):
    sealed = json.loads((PUBLIC / "provenance.json").read_text())["sha256"]
    manifest = json.loads(Path("manifest.json").read_text())
    require(
        digest("manifest.json") == MANIFEST
        and digest("instances_val2017.json") == manifest["annotations"]
        and digest(folder / "complete.json") == sealed["complete"],
        "Archive identity",
    )
    seal = json.loads((folder / "complete.json").read_text())["quality"]
    items = manifest["images"]
    index = {item["id"]: pos for pos, item in enumerate(items)}
    with (PUBLIC / "geometry-0.15.csv").open() as stream:
        require(
            [int(row["image"]) for row in csv.DictReader(stream)] == list(index),
            "Manifest order",
        )
    truth = COCO("instances_val2017.json")
    categories = sorted(truth.cats)
    tags = ("yoloe", "yoloe26")
    matches = {tag: {} for tag in tags}
    events = []
    false = Counter()
    for start in range(0, len(items), 100):
        block = items[start : start + 100]
        predictions = {tag: [] for tag in tags}
        for item in block:
            path = folder / "quality" / f"{item['id']}.npz"
            require(digest(path) == seal[path.name], "Quality digest")
            with np.load(path) as archive:
                for tag in tags:
                    predictions[tag].extend(restored(archive[tag], item, categories))
        for tag in tags:
            metric = evaluate(
                truth, [item["id"] for item in block], categories, predictions[tag]
            )
            for record in metric.evalImgs:
                if record is None:
                    continue
                image, category = record["image_id"], record["category_id"]
                for detection, match, ignored in zip(
                    record["dtIds"],
                    record["dtMatches"][0],
                    record["dtIgnore"][0],
                    strict=True,
                ):
                    entry = metric.cocoDt.anns[detection]
                    gt = -1 if ignored else int(match)
                    if gt > 0:
                        key = image, category, gt
                        require(key not in matches[tag], "Duplicate match")
                        matches[tag][key] = entry["location"]
                    if tag == "yoloe26":
                        events.append(
                            dict(
                                position=index[image],
                                category=category,
                                rank=entry["location"],
                                score=entry["score"],
                                gt=gt,
                            )
                        )
                    elif gt == 0:
                        false[index[image], category] += 1
    with (PUBLIC / "gt-0.15.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = tuple(int(row[field]) for field in ("image", "category", "gt"))
            for tag in tags:
                require(
                    matches[tag].pop(key, -1) == int(row[tag + "_50"]),
                    "GT replay drift",
                )
    require(not any(matches.values()), "Extra GT")
    output.mkdir(exist_ok=True)
    table(output / "ranked.csv", events)
    table(
        output / "v8_fp.csv",
        (
            dict(position=pos, category=cat, count=count)
            for (pos, cat), count in sorted(false.items())
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with redirect_stdout(None):
        recover(args.folder, PUBLIC / "budget")
