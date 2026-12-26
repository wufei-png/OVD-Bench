"""Compare signed annotation changes across v1.16 executions, after collection."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

from paired import BACKENDS, FILLS, MODELS, ROOT, digest, require, table


def engines(active):
    return BACKENDS[:2] if active == 5 else BACKENDS


def archive_events(run):
    import numpy as np

    from paired_cross import ledger

    public = ROOT / "results" / "paired"
    require(digest(run / "identity.json") == digest(public / "identity.json"), run)
    for active in (1, 5, 80):
        for model in MODELS:
            states = {}
            keys = None
            for engine in engines(active):
                for fill in FILLS if active != 80 else ("exact",):
                    setting = (
                        f"V{active}-{model}-{engine}-{fill}"
                        if active != 80
                        else f"B80-{model}-{engine}-1"
                    )
                    matches, _ = ledger(run, setting)
                    if keys is None:
                        keys = matches[:, :3]
                        require(len(np.unique(keys, axis=0)) == len(keys), "GT keys")
                    require(np.array_equal(keys, matches[:, :3]), setting)
                    states[f"{engine}_{fill}"] = matches[:, 3:] >= 0
            if model == "world" and active != 80:
                for case, fill in (("mask", "repeat"), ("zero_control", "zero")):
                    matches, _ = ledger(run, f"A{active}-world-ort32-{case}")
                    require(
                        np.array_equal(keys, matches[:, :3])
                        and np.array_equal(
                            matches[:, 3:] >= 0, states["ort32_" + fill]
                        ),
                        case,
                    )
            changed = np.any(
                [hits != states["ort32_exact"] for hits in states.values()], axis=0
            )
            for index, column in zip(*np.nonzero(changed)):
                image, category, annotation = keys[index]
                row = dict(
                    model=model,
                    active=active,
                    iou=(0.5, 0.75)[column],
                    image=image,
                    category=category,
                    annotation=annotation,
                )
                for engine in BACKENDS:
                    for fill in FILLS:
                        field = f"{engine}_{fill}"
                        row[field] = (
                            int(states[field][index, column])
                            if field in states
                            else None
                        )
                yield row


def changes(rows, left, right):
    result = {"loss": set(), "gain": set()}
    for row in rows:
        before, after = int(row[left]), int(row[right])
        if before != after:
            key = tuple(
                int(row[field]) for field in ("image", "category", "annotation")
            )
            result["loss" if before else "gain"].add(key)
    return result


def overlap(events, contrast, **metadata):
    for size in range(2, len(events) + 1):
        for group in combinations(events, size):
            for direction, opposite in (("loss", "gain"), ("gain", "loss")):
                sets = [events[name][direction] for name in group]
                shared, union = set.intersection(*sets), set.union(*sets)
                reverse = set.union(*(events[name][opposite] for name in group))
                yield dict(
                    **metadata,
                    contrast=contrast,
                    executions="/".join(group),
                    direction=direction,
                    counts="/".join(str(len(keys)) for keys in sets),
                    shared=len(shared),
                    union=len(union),
                    jaccard=len(shared) / len(union) if union else None,
                    shared_images=len({key[0] for key in shared}),
                    reversed=len(union & reverse),
                )


def summarize(rows):
    for active in (1, 5, 80):
        for model in MODELS:
            for iou in (0.5, 0.75):
                subset = [
                    row
                    for row in rows
                    if row["model"] == model
                    and int(row["active"]) == active
                    and float(row["iou"]) == iou
                ]
                metadata = dict(model=model, active=active, iou=iou)
                if active != 80:
                    for fill in ("repeat", "exact"):
                        events = {
                            engine: changes(
                                subset, engine + "_" + fill, engine + "_zero"
                            )
                            for engine in engines(active)
                        }
                        yield from overlap(events, fill + "_to_zero", **metadata)
                if active != 5:
                    for fill in FILLS if active == 1 else ("exact",):
                        events = {
                            engine: changes(
                                subset, "ort32_" + fill, engine + "_" + fill
                            )
                            for engine in BACKENDS[1:]
                        }
                        yield from overlap(events, "from_ort32_" + fill, **metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, help="Rebuild the event table from scores")
    args = parser.parse_args()
    path = args.output / "backend_events.csv"
    if args.run:
        args.output.mkdir(exist_ok=True, parents=True)
        table(path, archive_events(args.run))
    with path.open() as source:
        table(args.output / "overlap.csv", summarize(list(csv.DictReader(source))))
