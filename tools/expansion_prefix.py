"""Post hoc fixed-output deletion replay on the person01 archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from boundary_voc import match
from expansion import FLOOR, IOUS
from expansion_collect import inputs
from paired import digest, hashed, require, table
from postprocess import nms
from val_score import restored, suppress


def locations(rows):
    return rows[:, 0].astype(int).tolist()


def replay(rows, item, targets, removed):
    kept, _ = suppress(rows)
    changed, _ = suppress(rows[~np.isin(rows[:, 0], list(removed))])
    require(
        changed.tobytes() == nms(rows[~np.isin(rows[:, 0], list(removed))]).tobytes(),
        "NMS",
    )
    original = locations(kept)
    new = locations(changed)
    first = next((i for i, loc in enumerate(original) if loc in removed), len(original))
    prefix = kept[:first]
    require(prefix.tobytes() == changed[:first].tobytes(), "kept prefix")
    if first == len(original):
        require(kept.tobytes() == changed.tobytes(), "suppressed deletion")
    categories = range(1, 8)
    old_predictions = restored(kept, item, categories)
    new_predictions = restored(changed, item, categories)
    early = restored(prefix, item, categories)
    result = dict(
        candidates=len(rows),
        kept=len(kept),
        removed=len(removed),
        removed_kept=len(set(original) & removed),
        prefix=first,
        released=len(set(new) - set(original)),
        blocked=len(set(original) - set(new) - removed),
        old_sequence="|".join(map(str, original)),
        new_sequence="|".join(map(str, new)),
    )
    for key, threshold in IOUS.items():
        early_hits, _ = match(early, targets, threshold)
        old, old_fp = match(old_predictions, targets, threshold)
        new_hits, new_fp = match(new_predictions, targets, threshold)
        require(
            all(
                old[g] == new_hits[g] == loc
                for g, loc in early_hits.items()
                if loc >= 0
            ),
            "GT prefix",
        )
        result.update(
            {
                f"{name}_{key}": value
                for name, value in dict(
                    hits=sum(v >= 0 for v in old.values()),
                    prefix_hits=sum(v >= 0 for v in early_hits.values()),
                    lost=sum(v >= 0 > new_hits[g] for g, v in old.items()),
                    gained=sum(v < 0 <= new_hits[g] for g, v in old.items()),
                    switched=sum(
                        v >= 0 and new_hits[g] >= 0 and v != new_hits[g]
                        for g, v in old.items()
                    ),
                    fp_delta=new_fp - old_fp,
                    changes="|".join(
                        f"{g}:{v}>{new_hits[g]}"
                        for g, v in old.items()
                        if v != new_hits[g]
                    ),
                ).items()
            }
        )
    return result


def analyze(folder, run, out):
    evidence = json.loads((run / "evidence.json").read_text())
    items = inputs(folder, False)
    require(evidence["inputs"] == digest(folder / "inputs.json"), "inputs")
    natural, deletions = [], []
    for f, name in enumerate(("forecast.jsonl", "observed.jsonl")):
        require(digest(run / name) == evidence[name], name)
        for item, record in zip(
            items, map(json.loads, (run / name).read_text().splitlines()), strict=True
        ):
            image = item["id"]
            planes = np.load(run / f"{f}-{image}.npy")
            require(
                record["image"] == image and hashed(planes) == record["planes"], image
            )
            best = planes[4:10].max(0)
            labels = planes[4:10].argmax(0)
            stolen = (planes[10] > best) & (best >= FLOOR)
            before, after = (record["cells"][f"{f}{c}"] for c in (0, 1))
            for category in range(1, 7):
                loc = np.flatnonzero((labels == category - 1) & (best >= FLOOR))
                rows = np.column_stack(
                    (loc, labels[loc], best[loc], planes[:4, loc].T)
                ).astype(np.float32)
                targets = [g for g in item["gt"] if g["category"] == category]
                removed = set(loc[stolen[loc]].tolist())
                result = replay(rows, item, targets, removed)
                for cell, key in ((before, "old_sequence"), (after, "new_sequence")):
                    expected = [
                        int(row[0])
                        for s in cell["kept"]
                        if (row := np.frombuffer(bytes.fromhex(s), np.float32))[1]
                        == category - 1
                    ]
                    require(
                        result[key] == "|".join(map(str, expected)), "natural sequence"
                    )
                natural.append(
                    dict(
                        image=image,
                        fusion=f,
                        category=category,
                        any_image=int(stolen.any()),
                        **result,
                    )
                )
                for candidate in loc:
                    deletions.append(
                        dict(
                            image=image,
                            fusion=f,
                            category=category,
                            location=int(candidate),
                            **replay(rows, item, targets, {int(candidate)}),
                        )
                    )
    out.mkdir()
    table(out / "natural.csv", natural)
    table(out / "deletions.csv", deletions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "run", "out"):
        parser.add_argument(key, type=Path)
    analyze(**vars(parser.parse_args()))
