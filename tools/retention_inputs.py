"""Extract aggregate score-prefix costs using each archive's own decoder checkout."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import redirect_stdout
from itertools import islice
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.mask import iou as box_iou

from paired import ROOT, assignment, checked, digest, replay, require, shards, table
from val_score import evaluate, restored, suppress

PRIMARY = np.float32(0.15)
FLOOR = np.float32(0.001)
IOUS = (50, 75)


def zero_batches(run, images):
    from tools.paired_cross import GROUP

    identity = digest(run / "identity.json")
    for start, items in shards(images):
        folder = run / GROUP / str(start)
        seal = json.loads((folder / "seal.json").read_text())
        path = folder / "zero_control.npz"
        require(
            seal["identity"] == identity
            and seal["start"] == start
            and seal["ids"] == [item["id"] for item in items]
            and digest(path) == seal["hashes"][path.name],
            path,
        )
        predictions = []
        for item, (number, dense, labels, _, _) in zip(
            items, checked(path, items), strict=True
        ):
            require(not labels.any(), number)
            rows = suppress(replay(dense, labels, FLOOR))[0]
            predictions.extend(restored(rows, item, [1]))
        yield seal["ids"], predictions


def ranked_detections(run, images, categories, cutoff):
    from open_runtime import ranked_rows

    seal = json.loads((run / "complete.json").read_text())["quality"]
    for item in images:
        path = run / "quality" / f"{item['id']}.npz"
        require(digest(path) == seal[path.name], path)
        with np.load(path) as source:
            rows = ranked_rows(source["ranked"], len(categories), cutoff)
        yield item["id"], restored(rows, item, categories)


def ranked_batches(run, images, categories):
    detections = ranked_detections(run, images, categories, FLOOR)
    for _, items in shards(images, 100):
        predictions = []
        for _, rows in islice(detections, len(items)):
            predictions.extend(rows)
        yield [item["id"] for item in items], predictions


def replay_scores(batches, truth, categories, reference, high, low):
    """Check each matched location against both ledgers before using its score."""
    common = defaultdict(list)
    false = defaultdict(list)
    matches = {}
    for ids, predictions in batches:
        metric = evaluate(truth, ids, categories, predictions)
        for record in metric.evalImgs:
            if record is None:
                continue
            cat = record["category_id"]
            for iou, index in zip(IOUS, (0, 5), strict=True):
                for detection, gt, ignore in zip(
                    record["dtIds"],
                    record["dtMatches"][index],
                    record["dtIgnore"][index],
                    strict=True,
                ):
                    if ignore:
                        continue
                    row = metric.cocoDt.anns[detection]
                    score = row["score"]
                    if gt == 0:
                        false[iou, cat].append(score)
                    else:
                        key = (record["image_id"], cat, int(gt), iou)
                        require(key not in matches, key)
                        matches[key] = row["location"], score
    for before, after, minimum in zip(reference, high, low, strict=True):
        require(np.array_equal(before[:3], after[:3]), "High GT key")
        require(np.array_equal(before[:3], minimum[:3]), "Low GT key")
        for col, iou in enumerate(IOUS, 3):
            key = (*before[:3], iou)
            location, score = matches.pop(key, (-1, -1))
            require(location == minimum[col], key)
            require((location if score >= PRIMARY else -1) == after[col], key)
            if before[col] >= 0 and location >= 0:
                common[iou, before[1]].append(score)
    require(not matches, "Unexpected GT")
    return common, false


def zero(run):
    from tools.paired_cross import GROUP, PUBLIC, ledger

    require(digest(run / "identity.json") == digest(PUBLIC / "identity.json"), run)
    images = assignment(run)
    reference = ledger(run, GROUP + "-mask")[0]
    high = ledger(run, GROUP + "-zero_control")[0]
    low = ledger(run, GROUP + "-zero_control", "0.001")[0]
    return replay_scores(
        zero_batches(run, images),
        COCO("instances_val2017.json"),
        [1],
        reference,
        high,
        low,
    )


def endpoint_inputs(run):
    from check_generations import MANIFEST

    public = ROOT / "results/endpoints"
    seals = json.loads((public / "provenance.json").read_text())["sha256"]
    manifest = json.loads(Path("manifest.json").read_text())
    require(
        digest("manifest.json") == MANIFEST
        and digest("instances_val2017.json") == manifest["annotations"]
        and digest(run / "complete.json") == seals["complete"],
        "Endpoint identity",
    )
    for line in (public / "inputs.sha256").read_text().splitlines():
        sha, name = line.split()
        if name.startswith("model/") or name.endswith(".md"):
            require(digest(ROOT / name) == sha, name)
    truth = COCO("instances_val2017.json")
    high, low = (
        np.loadtxt(public / f"gt-{cut}.csv", delimiter=",", skiprows=1, dtype=int)
        for cut in (0.15, 0.001)
    )
    np.testing.assert_array_equal(high[:, :3], low[:, :3])
    return truth, manifest["images"], high, low


def upgrade(run):
    truth, images, high, low = endpoint_inputs(run)
    categories = sorted(truth.cats)
    return replay_scores(
        ranked_batches(run, images, categories),
        truth,
        categories,
        high[:, [0, 1, 2, 3, 8]],
        high[:, [0, 1, 2, 13, 18]],
        low[:, [0, 1, 2, 13, 18]],
    )


def support(run):
    """Find the first geometrically eligible returned rank for each persistent miss."""
    truth, images, high, low = endpoint_inputs(run)
    missing = defaultdict(list)
    matched = set()
    for iou, offset in zip(IOUS, (0, 5), strict=True):
        for before, after in zip(high, low, strict=True):
            image, cat, gt = before[:3]
            rank = after[13 + offset]
            if rank >= 0:
                matched.add((image, cat, iou, rank))
            elif before[3 + offset] >= 0:
                missing[image].append((cat, gt, iou))
    selected = [item for item in images if item["id"] in missing]
    for image, predictions in ranked_detections(run, selected, sorted(truth.cats), 0):
        for cat, gt, iou in missing[image]:
            target = truth.anns[gt]
            require(target["image_id"] == image and target["category_id"] == cat, gt)
            candidates = [row for row in predictions if row["category_id"] == cat]
            rank = class_rank = -1
            status = "absent"
            for index, row in enumerate(candidates):
                overlap = box_iou([row["bbox"]], [target["bbox"]], [0])[0, 0]
                if overlap < iou / 100:
                    continue
                rank = row["location"]
                class_rank = index
                if row["score"] < FLOOR:
                    status = "below"
                elif index >= 100:
                    status = "trimmed"
                else:
                    require((image, cat, iou, rank) in matched, "Unassigned valid box")
                    status = "assigned"
                break
            yield dict(
                iou=iou,
                image=image,
                category=cat,
                gt=gt,
                rank=rank,
                class_rank=class_rank,
                status=status,
            )


def empty(run):
    from padding_study import CHANNEL_IDS

    public = ROOT / "results/blank-full"
    seal = run / "score.json"
    require(
        digest(seal) == json.loads((public / "evidence.json").read_text())["score"],
        seal,
    )
    hashes = json.loads(seal.read_text())["files"]
    path = run / "All-1111-0.001.npz"
    points = public / "breakpoints.csv"
    for file in (path, points):
        require(digest(file) == hashes[file.name], file)
    common = defaultdict(list)
    false = {}
    with points.open() as stream:
        for row in csv.DictReader(stream):
            score = np.float32(row["score_1111"])
            if np.float32(row["score_0000"]) >= PRIMARY and score >= FLOOR:
                key = round(100 * float(row["iou"])), int(row["category"])
                common[key].append(score)
    with np.load(path) as data:
        for cat in CHANNEL_IDS:
            for iou, index in zip(IOUS, (0, 5), strict=True):
                false[iou, cat] = data[f"scores{cat}"][data[f"status{cat}"][index] == 0]
    return common, false


def frontier(hits, negatives):
    """Keep the largest common count at each attainable minimum FP cost."""
    scores, counts = np.unique(np.asarray(hits, np.float32), return_counts=True)
    costs = np.searchsorted(
        np.sort(-np.asarray(negatives, np.float32)), -scores[::-1], side="right"
    )
    ends = np.flatnonzero(np.diff(costs, append=-1))
    return zip(counts[::-1].cumsum()[ends], costs[ends], strict=True)


def curves(common, false):
    for iou in IOUS:
        categories = sorted(cat for level, cat in common if level == iou)
        for source in (common, false):
            source[iou, 0] = np.concatenate(
                [values for (level, _), values in source.items() if level == iou]
            )
        for cat in [0, *categories]:
            for kept, fp in frontier(common[iou, cat], false[iou, cat]):
                yield dict(iou=iou, category=cat, common=kept, fp=fp)


if __name__ == "__main__":
    cases = dict(zero=zero, upgrade=upgrade, empty=empty)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*cases, "support"])
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh output")
    with redirect_stdout(None):
        if args.case == "support":
            table(args.output, support(args.run))
        else:
            table(args.output, curves(*cases[args.case](args.run)))
