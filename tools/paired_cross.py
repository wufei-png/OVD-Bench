"""Post hoc CPU replay of the full A1 decoder, including off-diagonal inputs."""

import argparse
import json
from collections import Counter
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from paired import ROOT, assignment, checked, digest, require, shards, table
from paired_audit import read
from postprocess import nms
from val_score import evaluate, metrics, restored, suppress

PUBLIC = ROOT / "results" / "paired"
GROUP = "A1-world-ort32"
CASES = ("mask", "zero_control")
FACTORS = tuple(f"{value:04b}" for value in range(16))
PLANES = ("0000", "1100", "0011", "1111")


def ledger(run, setting, cutoff="0.15"):
    folder = run / "scores"
    name = f"{setting}-{cutoff}.npz"
    hashes = json.loads((folder / (setting + ".done")).read_text())
    require(digest(folder / name) == hashes[name], name)
    with np.load(folder / name) as source:
        return source["matches"], source["fp"]


def crossed(views):
    dense = [view[1] for view in views]
    for gate, rank, suppression in product(range(2), repeat=3):
        rows = views[gate][3].copy()
        locations = rows[:, 0].astype(int)
        rows[:, 2] = dense[rank][4, locations]
        rows[:, 3:] = dense[suppression][:4, locations].T
        kept = suppress(rows)[0]
        require(np.array_equal(kept, nms(rows)), "Crossed NMS parity")
        if gate == rank == suppression:
            require(np.array_equal(kept, views[gate][4]), "Direct endpoint")
        survivors = kept[:, 0].astype(int)
        for geometry in range(2):
            output = kept.copy()
            output[:, 3:] = dense[geometry][:4, survivors].T
            yield f"{gate}{rank}{suppression}{geometry}", output


def predictions(run, images):
    identity = digest(run / "identity.json")
    result = {key: [] for key in FACTORS}
    for start, items in shards(images):
        folder = run / GROUP / str(start)
        seal = json.loads((folder / "seal.json").read_text())
        require(
            seal["identity"] == identity
            and seal["start"] == start
            and seal["ids"] == [item["id"] for item in items],
            folder,
        )
        paths = [folder / (case + ".npz") for case in CASES]
        for path in paths:
            require(digest(path) == seal["hashes"][path.name], path)
        for item, first, second in zip(
            items, *(checked(path, items) for path in paths), strict=True
        ):
            for view in (first, second):
                require(not view[2].any() and np.isfinite(view[1]).all(), item["id"])
            for key, kept in crossed((first, second)):
                result[key].extend(restored(kept, item, [1]))
    return result


def outcomes(truth, ids, detections):
    metric = evaluate(truth, ids, [1], detections)
    locations, negatives = [], []
    for record in metric.evalImgs:
        if record is None:
            continue
        image = record["image_id"]
        for index, annotation in enumerate(record["gtIds"]):
            if record["gtIgnore"][index]:
                continue
            matches = record["gtMatches"][[0, 5], index]
            found = [
                metric.cocoDt.anns[int(match)]["location"] if match else -1
                for match in matches
            ]
            locations.append((image, 1, annotation, *found))
        false = (~record["dtIgnore"] & (record["dtMatches"] == 0)).sum(1)[[0, 5]]
        if false.any():
            negatives.append((image, 1, *false))
    return (
        np.array(sorted(locations), dtype=np.int64).reshape(-1, 5),
        np.array(sorted(negatives), dtype=np.int64).reshape(-1, 4),
        metrics(metric)["ap"],
    )


def verify_pilot(states, ids, iou):
    expected = next(
        row
        for row in read(PUBLIC / "hybrids.csv")
        if row["reference"] == GROUP + "-mask"
        and row["variant"] == GROUP + "-zero_control"
        and float(row["iou"]) == iou
    )
    counts = Counter(
        "".join(str(int(states[key][index])) for key in PLANES)
        for index in np.flatnonzero(ids)
    )
    for key in FACTORS:
        require(counts[key] == int(expected["pattern_" + key]), "D64 patterns")


def report(run, output):
    require(digest(run / "identity.json") == digest(PUBLIC / "identity.json"), run)
    images = assignment(run)
    ids = [item["id"] for item in images]
    require(ids == [int(row["image"]) for row in read(PUBLIC / "images.csv")], run)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
        results = {
            key: outcomes(truth, ids, rows)
            for key, rows in predictions(run, images).items()
        }
    for key, case in zip(("0000", "1111"), CASES, strict=True):
        setting = GROUP + "-" + case
        locations, negatives, ap = results[key]
        hits, fp = ledger(run, setting)
        require(np.array_equal(hits, locations) and np.array_equal(fp, negatives), case)
        expected = next(
            row for row in read(PUBLIC / "audit.csv") if row["setting"] == setting
        )
        require(abs(ap - float(expected["ap"])) < 1e-6, case)
        low, false = ledger(run, setting, "0.001")
        selected = hits[:, 3:] >= 0
        require(np.array_equal(hits[:, 3:][selected], low[:, 3:][selected]), "Prefix")
        results["low_" + case] = low, false, None
    keys = results["0000"][0][:, :3]
    require(len(keys) == 10777 and len(np.unique(keys, axis=0)) == len(keys), "GT")
    summaries, events = [], []
    for column, iou in enumerate((0.5, 0.75)):
        states = {}
        for key, (matches, fp, _) in results.items():
            require(np.array_equal(keys, matches[:, :3]), key)
            found = states[key] = matches[:, 3 + column] >= 0
            before = states["0000" if key in FACTORS else "low_mask"]
            summaries.append(
                dict(
                    iou=iou,
                    setting=key,
                    retained=(before & found).sum(),
                    lost=(before & ~found).sum(),
                    gained=(~before & found).sum(),
                    missed=(~before & ~found).sum(),
                    fp=fp[:, 2 + column].sum(),
                )
            )
        verify_pilot(states, np.isin(keys[:, 0], ids[:64]), iou)
        changed = np.any([states[key] != states["0000"] for key in FACTORS], axis=0)
        changed |= states["low_mask"] != states["low_zero_control"]
        for index in np.flatnonzero(changed):
            image, category, annotation = keys[index]
            events.append(
                dict(
                    image=image,
                    category=category,
                    annotation=annotation,
                    iou=iou,
                    **{
                        "hit_" + key: int(values[index])
                        for key, values in states.items()
                    },
                )
            )
    output.mkdir(exist_ok=True, parents=True)
    table(output / "decoder.csv", summaries)
    table(output / "decoder_events.csv", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.output)
