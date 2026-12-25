"""Compare location identities, confidence, geometry and GT changes by image."""

import argparse
from pathlib import Path

import numpy as np

from paired import assignment, contrasts, require, shards, table
from postprocess import corners
from val_stats import interval, transitions, weights


def geometry(first, second, aware):
    boxes = corners(first)
    used = np.zeros(len(first), bool)
    pairs = []
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    for index, box in enumerate(corners(second)):
        if used.all():
            break
        overlap = np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])
        intersection = np.maximum(overlap, 0).prod(axis=1)
        iou = intersection / np.maximum(
            areas + np.prod(box[2:] - box[:2]) - intersection, 1e-9
        )
        iou[used] = 0
        if aware:
            iou[first[:, 1] != second[index, 1]] = 0
        best = iou.argmax()
        if iou[best] >= 0.5:
            used[best] = True
            pairs.append((iou[best], first[best, 1] != second[index, 1]))
    return pairs


def series(run, setting, items):
    for start, block in shards(items):
        with np.load(
            run / setting.group / str(start) / (setting.case + ".npz")
        ) as source:
            require(
                source["ids"].tolist() == [item["id"] for item in block],
                "Pair coverage",
            )
            dense, labels, rows, kept, offsets, ends = (
                source[key]
                for key in ("dense", "labels", "rows", "kept", "offsets", "ends")
            )
        for index, item in enumerate(block):
            yield (
                item["id"],
                dense[index],
                labels[index],
                rows[offsets[index] : offsets[index + 1]],
                kept[ends[index] : ends[index + 1]],
            )


def describe(name, values):
    result = {}
    if len(values):
        result[name + "_mean"] = values.mean(dtype=np.float64)
        np.abs(values, out=values)
        median, tail = np.percentile(values, [50, 95], overwrite_input=True)
        result.update(
            {
                name + "_median_abs": median,
                name + "_p95_abs": tail,
                name + "_max_abs": values.max(),
            }
        )
    return {
        name + "_n": len(values),
        **{
            name + suffix: result.get(name + suffix)
            for suffix in ("_mean", "_median_abs", "_p95_abs", "_max_abs")
        },
    }


def compare(run, left, right, items, matrix):
    rows = []
    deltas = {
        name: []
        for name in (
            "score",
            "box",
            "candidate_score",
            "candidate_box",
            "final_score",
            "final_box",
        )
    }
    gt = [
        transitions(
            run / "scores", left, right, 0.15, [item["id"] for item in items], 0, column
        )
        for column in (0, 1)
    ]
    for index, (before, after) in enumerate(
        zip(series(run, left, items), series(run, right, items), strict=True)
    ):
        require(before[0] == after[0], "Image pair")
        diff = after[1] - before[1]
        deltas["score"].append(diff[4].copy())
        deltas["box"].append(diff[:4].flatten())
        paired = geometry(before[4], after[4], True)
        agnostic = geometry(before[4], after[4], False)
        row = dict(
            image=before[0],
            label_switch=np.count_nonzero(before[2] != after[2]),
            score_changed=np.count_nonzero(diff[4]),
            box_changed=np.count_nonzero(diff[:4].any(0)),
            matches=len(paired),
            unmatched_ref=len(before[4]) - len(paired),
            unmatched_var=len(after[4]) - len(paired),
            agnostic=len(agnostic),
            relabel=sum(int(change) for _, change in agnostic),
        )
        row["disagree"] = int(row["unmatched_ref"] + row["unmatched_var"] > 0)
        for level, first, second in (
            ("candidate", before[3], after[3]),
            ("final", before[4], after[4]),
        ):
            locations = np.intersect1d(
                first[:, 0], second[:, 0], assume_unique=True
            ).astype(int)
            switches = np.count_nonzero(before[2][locations] != after[2][locations])
            shared = locations[before[2][locations] == after[2][locations]]
            deltas[level + "_score"].append(diff[4, shared])
            deltas[level + "_box"].append(diff[:4, shared].ravel())
            row.update(
                {
                    level + "_switch": switches,
                    level + "_shared": len(shared),
                    level + "_removed": len(first) - len(shared),
                    level + "_added": len(second) - len(shared),
                    level + "_ids": int(
                        len(shared) != len(first) or len(shared) != len(second)
                    ),
                    level + "_count": int(len(first) != len(second)),
                    level + "_ordered": int(not np.array_equal(first, second)),
                }
            )
        for data, threshold in zip(gt, (50, 75)):
            lost, gained = data[index, 1:3]
            row[f"loss{threshold}"] = lost
            row[f"gain{threshold}"] = gained
            row[f"gt{threshold}_{row['final_ids']}{row['disagree']}"] = int(
                bool(lost or gained)
            )
        rows.append(row)
    folder = run / "agreement"
    folder.mkdir(exist_ok=True)
    name = left.name + "_" + right.name
    for row in rows:
        for threshold in (50, 75):
            for flags in ("00", "01", "10", "11"):
                row.setdefault(f"gt{threshold}_{flags}", 0)
    table(folder / (name + ".csv"), rows)
    result = dict(reference=left.name, variant=right.name, images=len(rows))
    for key in sorted(rows[0]):
        if key != "image":
            result[key] = sum(row[key] for row in rows)
    for key, parts in deltas.items():
        full = np.concatenate(parts)
        parts.clear()
        result.update(describe(key, full))
        del full
    events = (
        np.array([row["disagree"] for row in rows]).reshape(matrix.shape[1], -1).sum(1)
    )
    draws = matrix @ events / len(rows)
    low, high, valid = interval(draws)
    result.update(
        rate=events.sum() / len(rows),
        low=low,
        high=high,
        valid=valid,
        clusters=np.count_nonzero(events),
    )
    return result


def report(run, pilot):
    items = assignment(run, pilot)
    summaries = []
    for size in (1, 4):
        matrix = weights(len(items), size, 10000, 11601)
        for left, right in contrasts():
            if (size == 4) == (left.family == "B"):
                summaries.append(compare(run, left, right, items, matrix))
                print(left.name, right.name, flush=True)
        del matrix
    table(run / "agreement.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(args.run, args.pilot)
