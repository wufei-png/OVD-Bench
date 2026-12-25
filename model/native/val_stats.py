"""Paired cluster draws, annotation transitions and pooled AP reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np

from paired import SCORES, SETTINGS, assignment, contrasts, require, table
from val_score import filename


def weights(length, size, draws, seed):
    require(length % size == 0, "Broken clusters")
    generator = np.random.Generator(np.random.PCG64(seed))
    count = length // size
    return np.stack(
        [
            np.bincount(generator.integers(count, size=count), minlength=count)
            for _ in range(draws)
        ]
    ).astype(np.float64)


def class_ap(status, indices, positives):
    if not positives:
        return np.nan
    if not len(indices):
        return 0.0
    outcomes = status[:, indices]
    hits = np.cumsum(outcomes == 1, axis=1)
    total = np.cumsum(outcomes >= 0, axis=1)
    precision = hits / (total + np.spacing(1))
    envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    recall = np.linspace(0, 1, 101)
    positions = np.stack([np.searchsorted(row / positives, recall) for row in hits])
    return (
        100
        * np.take_along_axis(
            np.pad(envelope, ((0, 0), (0, 1))), positions, axis=1
        ).mean()
    )


def resample_ap(source, ids, size, draws):
    clusters = {number: index // size for index, number in enumerate(ids)}
    classes = sorted(key[2:] for key in source if key.startswith("gt"))
    values = np.zeros(len(draws))
    support = np.zeros(len(draws), int)
    for category in classes:
        counts = np.zeros(len(ids) // size)
        for image, count in source["gt" + category]:
            counts[clusters[image]] += count
        positives = draws @ counts
        images = source["ids" + category]
        scores = source["scores" + category]
        status = source["status" + category]
        order = np.argsort(-scores, kind="stable")
        starts = (
            np.flatnonzero(
                np.r_[
                    True, (np.diff(images[order]) != 0) | (np.diff(scores[order]) != 0)
                ]
            )
            if len(order)
            else np.array([], int)
        )
        lengths = np.diff(np.r_[starts, len(order)])
        group = np.array([clusters[image] for image in images[order[starts]]], int)
        for index in np.flatnonzero(positives):
            copies = np.repeat(np.arange(len(starts)), draws[index, group].astype(int))
            widths = lengths[copies]
            offsets = np.repeat(starts[copies] - (np.cumsum(widths) - widths), widths)
            indices = order[offsets + np.arange(len(offsets))]
            values[index] += class_ap(status, indices, positives[index])
            support[index] += 1
    return np.divide(
        values, support, out=np.full_like(values, np.nan), where=support > 0
    ), support


def interval(values):
    valid = values[np.isfinite(values)]
    return (
        (*np.percentile(valid, [2.5, 97.5]), len(valid))
        if len(valid)
        else (None, None, 0)
    )


def ap_report(folder, ids, size, draws):
    matrix = np.vstack(
        [np.ones(len(ids) // size), weights(len(ids), size, draws, 11602)]
    )
    estimates = {}
    for setting in SETTINGS.values():
        if not (
            setting.family == "A"
            if size == 1
            else setting.family == "B" and setting.backend == "trt16"
        ):
            continue
        with np.load(folder / (filename(setting, 0.15) + ".npz")) as source:
            values, support = resample_ap(source, ids, size, matrix)
        expected = json.loads((folder / (setting.name + ".json")).read_text())[0]["ap"]
        require(abs(values[0] - expected) < 1e-6, setting.name)
        estimates[setting] = values, support
    for left, right in contrasts():
        if (
            left not in estimates
            or right not in estimates
            or left.case == "zero_control"
        ):
            continue
        before, support = estimates[left]
        after, other = estimates[right]
        require(np.array_equal(support, other), "Class support")
        delta = after - before
        low, high, valid = interval(delta[1:])
        yield dict(
            reference=left.name,
            variant=right.name,
            delta=delta[0],
            low=low,
            high=high,
            valid=valid,
            classes=support[0],
            changed_support=np.sum(support[1:] != support[0]),
        )


def transitions(folder, left, right, cutoff, ids, category, column):
    index = {number: pos for pos, number in enumerate(ids)}

    def load(setting):
        with np.load(folder / (filename(setting, cutoff) + ".npz")) as source:
            matches, false = source["matches"], source["fp"]
        if category:
            matches, false = (rows[rows[:, 1] == category] for rows in (matches, false))
        fp = np.zeros(len(ids), int)
        np.add.at(fp, [index[number] for number in false[:, 0]], false[:, column + 2])
        return matches, fp

    first, fp0 = load(left)
    second, fp1 = load(right)
    require(np.array_equal(first[:, :3], second[:, :3]), "Annotation keys")
    before, after = first[:, 3 + column], second[:, 3 + column]
    hit, found = before >= 0, after >= 0
    outcomes = np.column_stack(
        (
            hit & found,
            hit & ~found,
            ~hit & found,
            ~hit & ~found,
            hit & found & (before != after),
        )
    )
    totals = np.zeros((len(ids), 5), int)
    np.add.at(totals, [index[number] for number in first[:, 0]], outcomes)
    require(totals[:, :4].sum() == len(first), "GT conservation")
    return np.column_stack((totals, fp0, fp1))


def ratios(data, size, matrix):
    common, lost, gained, missed, replaced, before, after = data.T
    eligible = common + lost + gained + missed
    affected = (lost > 0) | (gained > 0)
    result = dict(zip(("C", "L", "G", "M", "replaced", "fp0", "fp1"), data.sum(0)))
    result.update(
        N=eligible.sum(),
        loss_images=np.sum(lost > 0),
        gain_images=np.sum(gained > 0),
        both_images=np.sum((lost > 0) & (gained > 0)),
        max_loss=lost.max(),
        delta_fp=(after - before).sum(),
    )
    remaining = eligible.sum() - eligible
    subset = (remaining > 0) & (lost > 0)
    leave = (lost.sum() - lost[subset]) / remaining[subset]
    result.update(
        leave_min=min(leave, default=None), leave_max=max(leave, default=None)
    )
    for name, numerator, denominator, event in (
        ("loss", lost, eligible, lost),
        ("gain", gained, eligible, gained),
        ("conditional", lost, common + lost, lost),
        ("net", gained - lost, eligible, affected),
        ("fp_change", after - before, np.ones_like(before), after != before),
    ):
        result[name] = (
            numerator.sum() / denominator.sum() if denominator.sum() else None
        )
        clusters = np.count_nonzero(event.reshape(-1, size).any(1))
        result[name + "_clusters"] = clusters
        if matrix is None:
            continue
        if clusters:
            num, den = (
                matrix
                @ np.column_stack((numerator, denominator)).reshape(-1, size, 2).sum(1)
            ).T
            values = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        else:
            present = denominator.reshape(-1, size).sum(1) > 0
            valid = (
                np.any(matrix[:, present], axis=1)
                if present.sum() < len(present) // 4
                else matrix @ present > 0
            )
            values = np.where(valid, 0.0, np.nan)
        low, high, valid = interval(values)
        result.update(
            {
                name + "_low": low,
                name + "_high": high,
                name + "_valid": valid,
                name + "_status": "unresolved"
                if valid < 0.95 * len(matrix)
                else "fragile"
                if clusters < 10
                else "descriptive",
            }
        )
    return result


def report(run, pilot, draws, ap_draws):
    ids = [item["id"] for item in assignment(run, pilot)]
    folder = run / "scores"
    counts, ap = [], []
    for size in (1, 4):
        matrix = weights(len(ids), size, draws, 11601)
        for left, right in contrasts():
            if (left.family == "B") != (size == 4):
                continue
            for cutoff in SCORES if left.family == right.family == "A" else (0.15,):
                for category in range(6) if left.active == 5 else (0,):
                    for column, iou in enumerate((0.5, 0.75)):
                        data = transitions(
                            folder, left, right, cutoff, ids, category, column
                        )
                        counts.append(
                            dict(
                                reference=left.name,
                                variant=right.name,
                                cutoff=cutoff,
                                category=category,
                                iou=iou,
                                **ratios(data, size, matrix),
                            )
                        )
        del matrix
        ap.extend(ap_report(folder, ids, size, ap_draws))
    table(run / "counts.csv", counts)
    table(run / "ap_delta.csv", ap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--ap-draws", type=int, default=2000)
    args = parser.parse_args()
    report(args.run, args.pilot, args.draws, args.ap_draws)
