"""Trace losses and gains in both directions and replay crossed D64 outputs."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from paired import SCORES, assignment, contrasts, replay, require, table, winners
from val_agreement import series
from val_score import Pool, evaluate, filename, restored, suppress


def overlap(first, second):
    left, top, width, height = first
    other, upper, wide, tall = second
    area = max(0, min(left + width, other + wide) - max(left, other)) * max(
        0, min(top + height, upper + tall) - max(top, upper)
    )
    union = width * height + wide * tall - area
    return area / union if union else 0.0


def padded(box):
    center_x, center_y, width, height = map(float, box)
    return center_x - width / 2, center_y - height / 2, width, height


def events(run, left, right):
    changes = defaultdict(list)
    for cutoff in SCORES if left.family == right.family == "A" else (0.15,):

        def ledger(setting):
            with np.load(
                run / "scores" / (filename(setting, cutoff) + ".npz")
            ) as source:
                return source["matches"]

        first, second = ledger(left), ledger(right)
        require(np.array_equal(first[:, :3], second[:, :3]), "Keys")
        for column, threshold in ((3, 0.5), (4, 0.75)):
            for index in np.flatnonzero(
                (first[:, column] >= 0) != (second[:, column] >= 0)
            ):
                image, category, annotation = map(int, first[index, :3])
                changes[image].append(
                    (
                        cutoff,
                        threshold,
                        category,
                        annotation,
                        int(first[index, column]),
                        int(second[index, column]),
                    )
                )
    return changes


def inspect(view, location, item, category, target, threshold, cutoff, truth, raw):
    _, dense, labels, _, _ = view
    label = labels[location]
    categories = sorted(truth.cats)
    winner = categories[label]
    score = dense[4, location]
    box = dense[:4, location]
    rows = replay(dense, labels, cutoff)
    selected, parents = suppress(rows)
    result = dict(
        label=winner,
        score=score,
        distance=float(score) - float(np.float32(cutoff)),
        box=" ".join(map(str, box)),
        old_score=None,
        runner=None,
        gap=None,
        ties=None,
        rank=None,
        tied=None,
        suppressor=None,
        lead=None,
        nms_margin=None,
        category_rank=None,
        ignored=None,
        assigned=None,
        iou=None,
        margin=None,
    )
    if raw is not None:
        scores = raw[4:, location]
        order = np.argsort(-scores, kind="stable")
        result.update(
            old_score=scores[categories.index(category)],
            ties=np.count_nonzero(scores == score),
        )
        if len(order) > 1:
            result.update(runner=categories[order[1]], gap=score - scores[order[1]])
    single = np.array([[location, label, score, *box]], np.float32)
    converted = restored(single, item, categories)
    if converted:
        iou = overlap(converted[0]["bbox"], target["bbox"])
        result.update(iou=iou, margin=iou - threshold)
    failed = "class" if winner != category else None
    if score < np.float32(cutoff):
        return result, failed or "cutoff"
    index = np.searchsorted(rows[:, 0], location)
    parent = parents[index]
    result.update(
        rank=int(np.sum(rows[:, 2] > score) + np.sum(rows[:index, 2] == score) + 1),
        tied=np.count_nonzero(rows[:, 2] == score) > 1,
    )
    if parent >= 0:
        result.update(
            suppressor=int(rows[parent, 0]),
            lead=rows[parent, 2] - score,
            nms_margin=overlap(padded(box), padded(rows[parent, 3:])) - 0.45,
        )
        return result, failed or "nms"
    if failed or not converted:
        return result, failed or "clip"
    detections = [
        row
        for row in restored(selected, item, categories)
        if row["category_id"] == category
    ]
    rank = next(
        index for index, row in enumerate(detections) if row["location"] == location
    )
    result["category_rank"] = rank + 1
    if rank >= 100:
        return result, "cap"
    metric = evaluate(truth, [item["id"]], [category], detections)
    record = metric.evalImgs[0]
    column = 0 if threshold == 0.5 else 5
    require(
        metric.cocoDt.anns[record["dtIds"][rank]]["location"] == location,
        "Detection rank",
    )
    result.update(
        ignored=int(record["dtIgnore"][column, rank]),
        assigned=int(record["dtMatches"][column, rank]),
    )
    if result["assigned"] == target["id"]:
        return result, "hit"
    if result["iou"] < threshold:
        return result, "localization"
    return result, "ignored" if result["ignored"] else "reassignment" if result[
        "assigned"
    ] else "unresolved"


def raw_at(run, setting, index):
    return np.load(run / setting.group / "0" / f"{setting.case}-{index}.npy")


def trace(run, items, truth, left, right):
    changes = events(run, left, right)
    if not changes:
        return
    for index, (first, second) in enumerate(
        zip(series(run, left, items), series(run, right, items), strict=True)
    ):
        image = first[0]
        if image not in changes:
            continue
        raw = [
            raw_at(run, setting, index) if index < 64 else None
            for setting in (left, right)
        ]
        for cutoff, threshold, category, annotation, before, after in changes.pop(
            image
        ):
            location = max(before, after)
            target = truth.anns[annotation]
            result = dict(
                reference=left.name,
                variant=right.name,
                index=index,
                image=image,
                cutoff=cutoff,
                iou=threshold,
                category=category,
                annotation=annotation,
                transition="loss" if before >= 0 else "gain",
                location=location,
                prediction_iou=overlap(
                    *(padded(view[1][:4, location]) for view in (first, second))
                ),
            )
            for side, (view, planes) in enumerate(zip((first, second), raw)):
                details, stage = inspect(
                    view,
                    location,
                    items[index],
                    category,
                    target,
                    threshold,
                    cutoff,
                    truth,
                    planes,
                )
                require(
                    (stage == "hit") == ((before, after)[side] >= 0),
                    "Match reconstruction",
                )
                if stage != "hit":
                    result["stage"] = stage
                result.update({f"{key}{side}": value for key, value in details.items()})
            yield result
    require(not changes, "Untraced images")


def hybrids(run, items, truth, left, right):
    ids = [item["id"] for item in items[:64]]
    categories = sorted(truth.cats)[: left.active]
    pools = [Pool(truth, ids, categories) for _ in range(4)]
    predictions = [[] for _ in pools]
    for index, item in enumerate(items[:64]):
        first, second = (
            winners(raw_at(run, setting, index), setting.active)
            for setting in (left, right)
        )
        for pos, (boxes, scores) in enumerate(
            ((first, first), (first, second), (second, first), (second, second))
        ):
            dense = np.vstack((boxes[0][:4], scores[0][4]))
            kept = suppress(replay(dense, scores[1]))[0]
            predictions[pos].extend(restored(kept, item, categories))
    for pool, rows in zip(pools, predictions):
        pool.add(ids, rows)
        pool.finish()
    for setting, pool in ((left, pools[0]), (right, pools[-1])):
        with np.load(run / "scores" / (filename(setting, 0.15) + ".npz")) as source:
            expected = {
                (image, category, annotation): [first, second]
                for image, category, annotation, first, second in source["matches"]
                if image in ids
            }
        require(expected == pool.ledger, "D64 replay")
    for column, iou in enumerate((0.5, 0.75)):
        counts = defaultdict(int)
        for key in pools[0].ledger:
            pattern = "".join(str(int(pool.ledger[key][column] >= 0)) for pool in pools)
            counts[pattern] += 1
        yield dict(
            reference=left.name,
            variant=right.name,
            iou=iou,
            **{f"pattern_{value:04b}": counts[f"{value:04b}"] for value in range(16)},
        )


def report(run, pilot):
    items = assignment(run, pilot)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    traces, diagnostics = [], []
    for left, right in contrasts():
        with redirect_stdout(None):
            traces.extend(trace(run, items, truth, left, right))
            diagnostics.extend(hybrids(run, items, truth, left, right))
        print(left.name, right.name, flush=True)
    table(run / "hybrids.csv", diagnostics)
    if traces:
        table(run / "traces.csv", traces)
    else:
        (run / "traces.csv").write_text("reference,variant,transition\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.run, args.pilot)
