"""Post hoc descriptive joins only. Never delete or rerank a prediction."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from check_generations import MANIFEST
from open_runtime import ranked_rows
from paired import digest, require, table
from val_score import restored


def audit(folder, items, categories, seal, cutoff):
    assignments = defaultdict(list)
    with (folder / f"gt-{cutoff}.csv").open() as stream:
        for row in csv.DictReader(stream):
            assignments[int(row["image"])].append(row)
    totals = Counter()
    hits = Counter()
    for item in items:
        number = item["id"]
        path = folder / "quality" / f"{number}.npz"
        require(digest(path) == seal[path.name], "Quality digest")
        with np.load(path) as source:
            raw = source["ranked"]
        rows = ranked_rows(raw, 80, cutoff)
        valid = {entry["location"] for entry in restored(rows, item, categories)}
        seen = defaultdict(set)
        counts = Counter()
        kept = {}
        for rank, box in enumerate(raw[0, : len(rows)]):
            key = tuple(box[:4])
            category = categories[int(box[5])]
            group = (
                "first"
                if not seen[key]
                else "extra"
                if category not in seen[key]
                else "repeat"
            )
            seen[key].add(category)
            cap = int(len(rows) == 300)
            if rank not in valid:
                status = "empty"
            else:
                counts[category] += 1
                status = "trimmed" if counts[category] > 100 else "evaluated"
            totals[cap, group, status] += 1
            if status == "evaluated":
                kept[rank] = (category, group)
        for iou in range(50, 100, 5):
            used = set()
            for row in assignments[number]:
                rank = int(row[f"yoloe26_{iou}"])
                if rank < 0:
                    continue
                category, group = kept[rank]
                require(
                    category == int(row["category"]) and rank not in used,
                    "GT rank assignment",
                )
                used.add(rank)
                hits[int(len(rows) == 300), group, iou] += 1
    for filled, group in sorted({(cap, name) for cap, name, _ in totals}):
        yield dict(
            cutoff=cutoff,
            filled=filled,
            group=group,
            **{
                status: totals[filled, group, status]
                for status in ("empty", "trimmed", "evaluated")
            },
            **{f"tp{iou}": hits[filled, group, iou] for iou in range(50, 100, 5)},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    categories = sorted(map(int, manifest["categories"]))
    seal = json.loads((folder / "complete.json").read_text())["quality"]
    table(
        folder / "labels.csv",
        (
            row
            for cutoff in (0.15, 0.001)
            for row in audit(folder, manifest["images"], categories, seal, cutoff)
        ),
    )
