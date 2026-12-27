"""Post hoc FP cost of retaining the reference GT hits on three fixed decoders."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
CURVES = RESULTS / "retention"


def rows(name):
    with (RESULTS / name).open() as stream:
        return list(csv.DictReader(stream))


def class_cost(curves):
    """Minimum FP to retain at least h reference hits with one prefix per class."""
    cost = np.zeros(1, dtype=np.int64)
    for pairs in curves:
        # A dominated prefix can be dropped since the target is a lower bound.
        updated = np.full(len(cost) + pairs[-1, 0], cost[-1] + pairs[-1, 1])
        updated[: len(cost)] = cost
        for hits, fp in pairs:
            window = updated[hits : hits + len(cost)]
            np.minimum(window, cost + fp, out=window)
        cost = np.minimum.accumulate(updated[::-1])[::-1]
    return cost


def zero(iou):
    settings = {
        row["setting"]: row
        for row in rows("review/decoder.csv")
        if float(row["iou"]) == iou / 100
    }
    lost = [
        row
        for row in rows("review/decoder_events.csv")
        if float(row["iou"]) == iou / 100
        and row["hit_0000"] == "1"
        and row["hit_1111"] == "0"
    ]
    return dict(
        reference=int(settings["0000"]["retained"]),
        budget=int(settings["0000"]["fp"]),
        lost=len(lost),
        recovered=sum(int(row["hit_low_zero_control"]) for row in lost),
        floor_fp=int(settings["low_zero_control"]["fp"]),
    )


def upgrade(iou):
    high, low = (
        np.loadtxt(
            RESULTS / f"endpoints/gt-{cut}.csv", skiprows=1, delimiter=",", dtype=int
        )
        for cut in (0.15, 0.001)
    )
    np.testing.assert_array_equal(high[:, :3], low[:, :3])
    matched = high[:, 3:] >= 0
    np.testing.assert_array_equal(high[:, 3:][matched], low[:, 3:][matched])
    index = (iou - 50) // 5
    before = matched[:, index]
    lost = before & ~matched[:, index + 10]
    recovered = lost & (low[:, 13 + index] >= 0)
    persistent = high[lost & ~recovered, :3]
    support = [row for row in rows("retention/support.csv") if int(row["iou"]) == iou]
    keys = sorted(
        (int(row["image"]), int(row["category"]), int(row["gt"])) for row in support
    )
    np.testing.assert_array_equal(keys, persistent)
    status = Counter(row["status"] for row in support)
    filled = [
        int(row["image"])
        for row in rows("endpoints/geometry-0.001.csv")
        if int(row["cap"])
    ]
    counts = {
        row["cutoff"]: row
        for row in rows("endpoints/counts.csv")
        if row["group"] == "all" and int(row["iou"]) == iou
    }
    return dict(
        reference=before.sum(),
        budget=int(counts["0.15"]["v8_fp"]),
        lost=lost.sum(),
        recovered=recovered.sum(),
        floor_fp=int(counts["0.001"]["ranked_fp"]),
        persistent_unfilled=np.count_nonzero(~np.isin(persistent[:, 0], filled)),
        absent=status["absent"],
        below=status["below"],
        trimmed=status["trimmed"],
        assigned=status["assigned"],
    )


def empty(iou):
    def aggregate(row):
        return float(row["iou"]) == iou / 100 and row["category"] == "0"

    (flow,) = (row for row in rows("empty/flows.csv") if aggregate(row))
    (fixed,) = (
        row
        for row in rows("invariance/counts.csv")
        if aggregate(row) and row["reference"] == "mask" and row["variant"] == "empty"
    )
    return dict(
        reference=int(fixed["both"]) + int(fixed["lost"]),
        budget=int(flow["mask_fp_0.15"]),
        lost=int(flow["lost_high"]),
        recovered=int(flow["recovered_same"]) + int(flow["recovered_other"]),
        floor_fp=int(flow["empty_fp_0.001"]),
    )


def summary():
    for study in (zero, upgrade, empty):
        name = study.__name__
        data = np.loadtxt(CURVES / f"{name}.csv", skiprows=1, delimiter=",", dtype=int)
        for iou in (50, 75):
            counts = study(iou)
            budget = counts["budget"]
            reference = counts["reference"]
            remaining = counts["lost"] - counts["recovered"]
            levels = data[data[:, 0] == iou]
            groups = [
                levels[levels[:, 1] == cat, 2:] for cat in np.unique(levels[:, 1])
            ]
            for pairs in groups:
                if (np.diff(pairs, axis=0) <= 0).any():
                    raise ValueError("Dominated or unordered prefix")
            pooled = groups[0]
            cost = class_cost(groups[1:])
            if pooled[-1, 0] != len(cost) - 1 or len(cost) - 1 != reference - remaining:
                raise ValueError("Low-floor retention mismatch")
            target = (9 * reference + 9) // 10
            yield dict(
                study=name,
                iou=iou,
                **counts,
                persistent=remaining,
                global_max=pooled[pooled[:, 1] <= budget, 0].max(initial=0),
                class_max=np.searchsorted(cost, budget, side="right") - 1,
                fp_for_90=cost[target] if target < len(cost) else None,
                fp_for_all_reachable=cost[-1],
            )


if __name__ == "__main__":
    results = list(summary())
    with (CURVES / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "study",
                "iou",
                "reference",
                "budget",
                "lost",
                "recovered",
                "floor_fp",
                "persistent",
                "persistent_unfilled",
                "absent",
                "below",
                "trimmed",
                "assigned",
                "global_max",
                "class_max",
                "fp_for_90",
                "fp_for_all_reachable",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(results)
