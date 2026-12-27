"""Post hoc CPU replay: simultaneous Empty exceptions and held-out FP budgets."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from blank_report import rows
from blank_rules import FLOOR
from blank_run import ARMS, read
from padding_study import CHANNEL_IDS
from paired import ROOT, digest, require, table

RESULTS = ROOT / "results"
FULL = RESULTS / "blank-full"
PRIMARY = np.float32(0.15)
FOLDS = 5


def sweep(scores):
    """Count (max missed score, min hit score] intervals at every FP32 boundary."""
    cuts = np.unique(np.r_[np.float32(FLOOR), scores[scores >= FLOOR], np.float32(1)])
    counts = {}
    ever = {}
    for cell in ("00", "01", "10", "11"):
        hit = np.array([True, cell[0] == "1", cell[1] == "1", False])
        lower = scores[~hit].max(axis=0)
        upper = scores[hit].min(axis=0)
        valid = (upper >= FLOOR) & (upper > lower)
        ever[cell] = valid
        starts = np.searchsorted(np.sort(lower[valid]), cuts, side="left")
        ends = np.searchsorted(np.sort(upper[valid]), cuts, side="left")
        counts[cell] = starts - ends
    losses = sum(counts.values())
    exceptions = losses - counts["01"]
    widths = np.diff(cuts.astype(np.float64), prepend=FLOOR)
    peak = exceptions.max()
    summary = dict(
        cutoffs=len(cuts),
        ever_loss=np.logical_or.reduce(list(ever.values())).sum(),
        ever_exception=(ever["00"] | ever["10"] | ever["11"]).sum(),
        loss_width=np.sum(losses * widths),
        exception_width=np.sum(exceptions * widths),
        peak=peak,
        peak_width=widths[exceptions == peak].sum(),
    )
    peaks = []
    for index in np.flatnonzero(exceptions == peak):
        peaks.append(
            dict(
                lower=float(cuts[max(0, index - 1)]),
                lower_closed=int(index == 0),
                upper=float(cuts[index]),
                losses=losses[index],
                exceptions=exceptions[index],
                **{"cell_" + key: values[index] for key, values in counts.items()},
            )
        )
    return summary, peaks


def manifest():
    ordered = rows(RESULTS / "paired/images.csv")
    indices = {int(row["image"]): int(row["index"]) for row in ordered}
    require(
        len(ordered) == 5000 and list(indices.values()) == list(range(5000)),
        "Manifest order",
    )
    return indices


def partitions(records, indices):
    summary, peaks = [], []
    for iou in (0.5, 0.75):
        subset = [row for row in records if float(row["iou"]) == iou]
        pilot = np.array([indices[int(row["image"])] < 64 for row in subset])
        scores = np.array(
            [[row["score_" + arm] for row in subset] for arm in ARMS], np.float32
        )
        for name, selected in (("D64", pilot), ("R4936", ~pilot), ("All", slice(None))):
            meta = dict(cohort=name, iou=iou)
            totals, maxima = sweep(scores[:, selected])
            summary.append(dict(**meta, **totals))
            peaks.extend(dict(**meta, **row) for row in maxima)
    return summary, peaks


def fit_cutoff(scores, status, budget):
    """Lowest observed nonignored training score admitting at most budget FP."""
    observed = scores[status >= 0]
    false = np.sort(scores[status == 0])[::-1]
    if len(false) <= budget:
        return observed.min()
    feasible = observed[observed > false[budget]]
    if feasible.size:
        return feasible.min()
    return np.nextafter(observed.max(), np.float32(np.inf))


def detections(folder, arm, indices):
    with (
        np.load(folder / f"All-{arm}-0.001.npz") as low,
        np.load(folder / f"All-{arm}-0.15.npz") as high,
    ):

        def column(pool, name):
            return np.concatenate(
                [pool[f"{name}{cat}"] for cat in CHANNEL_IDS], axis=-1
            )

        scores = column(low, "scores")
        status = column(low, "status")[0]
        images = column(low, "ids")
        keep = scores >= PRIMARY
        for name, data in (("scores", scores), ("ids", images), ("status", status)):
            expected = column(high, name)
            if name == "status":
                expected = expected[0]
            require(np.array_equal(data[keep], expected), f"{arm} prefix: {name}")
        folds = np.array([indices[image] % FOLDS for image in images])
        return folds, scores, status


def calibration(folder, records, indices):
    targets = [row for row in records if row["iou"] == "0.5"]
    gt_fold = np.array([indices[int(row["image"])] % FOLDS for row in targets])
    arms = ("0000", "1111", "0111")
    scores = {
        arm: np.array([row["score_" + arm] for row in targets], np.float32)
        for arm in arms
    }
    locations = {
        arm: np.array([row["loc_" + arm] for row in targets], int) for arm in arms
    }
    pools = {arm: detections(folder, arm, indices) for arm in arms}
    mask_fold, mask_score, mask_status = pools["0000"]
    empty_fold, empty_score, empty_status = pools["1111"]
    budgets = []
    cutoffs = []
    for fold in range(FOLDS):
        budget = np.count_nonzero(
            (mask_fold != fold) & (mask_score >= PRIMARY) & (mask_status == 0)
        )
        train = empty_fold != fold
        cutoff = fit_cutoff(empty_score[train], empty_status[train], budget)
        spent = np.count_nonzero(train & (empty_score >= cutoff) & (empty_status == 0))
        require(FLOOR <= cutoff <= 1 and spent <= budget, "Training budget")
        budgets.append(
            dict(fold=fold, budget=budget, spent=spent, cutoff=float(cutoff))
        )
        cutoffs.append(cutoff)

    reference = scores["0000"] >= PRIMARY
    original_loss = reference & (scores["1111"] < PRIMARY)
    paired = []
    hits = {}
    for label, arm in (
        ("Mask", "0000"),
        ("Empty", "1111"),
        ("Adjusted", "1111"),
        ("Mask12", "0111"),
    ):
        folds, values, status = pools[arm]
        thresholds = (
            np.array(cutoffs) if label == "Adjusted" else np.full(FOLDS, PRIMARY)
        )
        hit = scores[arm] >= thresholds[gt_fold]
        hits[label] = hit.astype(int)
        selected = values >= thresholds[folds]
        same = locations[arm] == locations["0000"]
        for fold in (*range(FOLDS), "All"):
            held = selected if fold == "All" else selected & (folds == fold)
            target = True if fold == "All" else gt_fold == fold
            matched = hit & target
            baseline = reference & target
            require(
                matched.sum() == np.count_nonzero(held & (status == 1)),
                "GT/detection TP",
            )
            paired.append(
                dict(
                    method=label,
                    fold=fold,
                    tp=matched.sum(),
                    fp=np.count_nonzero(held & (status == 0)),
                    common=(baseline & matched).sum(),
                    switched=(baseline & matched & ~same).sum(),
                    lost=(baseline & ~matched).sum(),
                    gained=(~baseline & matched).sum(),
                    recovered=(original_loss & matched).sum(),
                    recovered_same=(original_loss & matched & same).sum(),
                )
            )
    patterns = Counter(zip(*hits.values(), strict=True))
    flows = [
        dict(zip(hits, pattern, strict=True), count=count)
        for pattern, count in sorted(patterns.items())
    ]
    return budgets, paired, flows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seal = args.score / "score.json"
    require(digest(seal) == read(FULL / "evidence.json")["score"], "Score seal")
    files = read(seal)["files"]
    for name, sha in files.items():
        require(digest(args.score / name) == sha, name)
    require(
        digest(FULL / "breakpoints.csv") == files["breakpoints.csv"], "Public scores"
    )
    records = rows(FULL / "breakpoints.csv")
    indices = manifest()
    summary, peaks = partitions(records, indices)
    budgets, paired, flows = calibration(args.score, records, indices)
    args.output.mkdir(parents=True, exist_ok=False)
    table(args.output / "sweep.csv", summary)
    table(args.output / "peaks.csv", peaks)
    table(args.output / "budgets.csv", budgets)
    table(args.output / "paired.csv", paired)
    table(args.output / "flows.csv", flows)


if __name__ == "__main__":
    main()
