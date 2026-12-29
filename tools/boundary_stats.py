"""Paired VOC bootstrap, empirical gates and risk baselines."""

import argparse
import csv
from pathlib import Path

import numpy as np

from boundary_replay import table
from boundary_transfer import DIRECTIONS, GRID
from paired import require

DRAWS = 10000


def numbers(rows, key):
    return np.array(
        [float(r[key]) if r[key] not in ("", None) else np.nan for r in rows]
    )


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def summary(values):
    good = values[1:][np.isfinite(values[1:])]
    low, high = np.percentile(good, [2.5, 97.5]) if len(good) else (None, None)
    return dict(
        value=values[0] if np.isfinite(values[0]) else None,
        low=low,
        high=high,
        valid=len(good),
    )


def grouped_ap(labels, scores, ids, weights):
    """Descending grouped-score precision at each recall jump. Row zero is the sample."""
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    values = []
    for start in range(0, len(weights), 128):
        w = weights[start : start + 128, ids[order]]
        rank = w.cumsum(axis=1)[:, ends]
        hits = (w * labels[order]).cumsum(axis=1)[:, ends]
        increments = np.diff(hits, axis=1, prepend=0)
        precision = np.divide(
            hits, rank, out=np.zeros_like(hits, float), where=rank > 0
        )
        ap = ratio((increments * precision).sum(1), hits[:, -1])
        ap[hits[:, -1] == rank[:, -1]] = np.nan
        values.append(ap)
    return np.concatenate(values)


def weighted(values, ids, weights):
    counts = np.bincount(ids, minlength=weights.shape[1])
    total = np.bincount(ids, weights=values, minlength=weights.shape[1])
    return ratio(weights @ total, weights @ counts)


def primary(rows, index, draws, weights):
    metrics = {}
    valid = np.array([r["status"] == "resolved" for r in rows])
    ids = np.array([index[r["image"]] for r in rows])
    metrics["coverage"] = weighted(valid, ids, weights)
    subset = [r for r in rows if r["status"] == "resolved"]
    if not subset:
        return metrics
    idx = ids[valid]
    lo, hi = numbers(subset, "low"), numbers(subset, "high")
    estimate = numbers(subset, "estimate")
    finite = np.isfinite(estimate)
    metrics["signed_lower"] = weighted((estimate - hi)[finite], idx[finite], weights)
    metrics["signed_upper"] = weighted((estimate - lo)[finite], idx[finite], weights)
    for name, accepted in (
        ("correct", numbers(subset, "predicted") > 0),
        ("unique", numbers(subset, "near") == 1),
    ):
        metrics[name + "_coverage"] = weighted(accepted, idx, weights)
        metrics[name + "_selective"] = weighted(
            numbers(subset, name)[accepted], idx[accepted], weights
        )
    for name in (
        "width",
        "lower",
        "upper",
        "correct",
        "unique",
        "overlap",
        "same_set",
        "fixed_site",
    ):
        metrics[name] = weighted(numbers(subset, name), idx, weights)
    # Draw whole images including missing brackets; reshape by original image order.
    for name in ("width", "lower", "upper"):
        values = numbers(rows, name).reshape(len(index), -1)
        drawn = values[draws].reshape(len(draws), -1)
        for q in (50, 95):
            metrics[f"{name}_p{q}"] = np.r_[
                np.nanpercentile(values, q), np.nanpercentile(drawn, q, axis=1)
            ]
    for name, baseline in (
        ("constant", 0.1),
        (
            "median",
            np.array(
                [
                    0.09072735 if r["direction"] == "empty" else 0.06334362
                    for r in subset
                ]
            ),
        ),
    ):
        lower = np.maximum(0, np.maximum(lo - baseline, baseline - hi))
        metrics[name + "_lower"] = weighted(lower, idx, weights)
        metrics[name + "_gain"] = weighted(
            lower - numbers(subset, "upper"), idx, weights
        )
    for b in (12, 21):
        hits = numbers(subset, "block") == b
        metrics[f"block{b}"] = weighted(hits, idx, weights)
        metrics[f"block{b}_gain"] = metrics["correct"] - metrics[f"block{b}"]
    return metrics


def grid_metrics(rows, index, weights):
    ids = np.array([index[r["image"]] for r in rows])
    t = numbers(rows, "t")
    truth = numbers(rows, "block") > 0
    estimates = np.array(
        [0.09072735 if r["direction"] == "empty" else 0.06334362 for r in rows]
    )
    rules = dict(
        mask=numbers(rows, "predicted") > 0,
        constant=t > 0.1,
        median=t > estimates,
        always=t >= 0,
        never=t < 0,
    )
    result = []
    values = {}
    for rule, guess in rules.items():
        tp = np.sum(guess & truth)
        tn = np.sum(~guess & ~truth)
        tpr = weighted(guess[truth], ids[truth], weights)
        tnr = weighted(~guess[~truth], ids[~truth], weights)
        values[rule] = (tpr + tnr) / 2
        result.append(
            dict(
                rule=rule,
                n=len(rows),
                tp=tp,
                fp=guess.sum() - tp,
                tn=tn,
                fn=truth.sum() - tp,
                sensitivity=tpr[0],
                specificity=tnr[0],
                **summary(values[rule]),
            )
        )
    return result, dict(
        balanced=values["mask"],
        **{k + "_ba_gain": values["mask"] - values[k] for k in ("constant", "median")},
    )


def risk(rows, index, weights, full):
    ids = np.array([index[r["image"]] for r in rows])
    y = (numbers(rows, "loss50") + numbers(rows, "gain50")) > 0
    t = numbers(rows, "t")
    d = np.array([r["direction"] == "empty" for r in rows], float)
    predictors = {
        key: numbers(rows, key)
        for key in ("risk", "wins", "excess", "margin", "gt", "tp50")
    }
    predictors.update(direction=d, t=t, combined=t * 100 + d)
    result = []
    benefit = None
    if y.any() and not y.all():
        w = weights if full else weights[:1]
        base = weighted(y, ids, w)
        forecasts = {k: grouped_ap(y, v, ids, w) for k, v in predictors.items()}
        benefit = forecasts["risk"] - base
    for name in predictors:
        scores = forecasts[name] if benefit is not None else np.array([np.nan])
        delta = forecasts["risk"] - scores if benefit is not None else scores
        result.append(
            dict(
                rule=name,
                n=len(rows),
                events=y.sum(),
                prevalence=y.mean(),
                **summary(scores),
                **{"gain_" + k: v for k, v in summary(delta).items()},
            )
        )
    return result, benefit


def analyze(folder, out):
    out.mkdir()
    with (folder / "brackets.csv").open() as stream:
        brackets = list(csv.DictReader(stream))
    with (folder / "decisions.csv").open() as stream:
        decisions = list(csv.DictReader(stream))
    index = {
        key: i for i, key in enumerate(dict.fromkeys(r["image"] for r in brackets))
    }
    require(len(index) == 256, "sample")
    draws = np.random.default_rng(20261227).integers(256, size=(DRAWS, 256))
    weights = np.vstack((np.ones(256), [np.bincount(x, minlength=256) for x in draws]))
    base = []
    risks = []
    tests = []
    propagation = []
    for model in ("s", "m"):
        pairs = [r for r in brackets if r["model"] == model]
        allrows = [r for r in decisions if r["model"] == model]
        fixed = [r for r in allrows if r["kind"] == "fixed"]
        require(len(fixed) == 3072, "fixed coverage")
        cells = []
        for d in ("all", *DIRECTIONS):
            subset = [r for r in pairs if d == "all" or r["direction"] == d]
            selected = [r for r in fixed if d == "all" or r["direction"] == d]
            metrics = primary(subset, index, draws, weights)
            for point in ("all", *GRID):
                rows = [r for r in selected if point == "all" or float(r["t"]) == point]
                details = dict(model=model, direction=d, t=point)
                entries, ba = grid_metrics(rows, index, weights)
                tests.extend(dict(**details, **entry) for entry in entries)
                if point == "all":
                    metrics.update(ba)
                entries, benefit = risk(rows, index, weights, True)
                risks.extend(dict(**details, group="all", **entry) for entry in entries)
                if d != "all" and point != "all" and benefit is not None:
                    cells.append(benefit)
                for key in ("gt", "tp50"):
                    for count in range(3):
                        group = [r for r in rows if min(2, int(r[key])) == count]
                        if group:
                            entries, _ = risk(group, index, weights, False)
                            risks.extend(
                                dict(**details, group=f"{key}_{count}", **entry)
                                for entry in entries
                            )
                target = [r for r in rows if int(r["gt"])]
                entries, _ = risk(target, index, weights, True)
                risks.extend(
                    dict(**details, group="eligible", **entry) for entry in entries
                )
            base.extend(
                dict(model=model, direction=d, metric=k, **summary(v))
                for k, v in metrics.items()
            )
        if cells:
            base.append(
                dict(
                    model=model,
                    direction="all",
                    metric="within_cell_ap_gain",
                    **summary(np.mean(cells, axis=0)),
                )
            )
        groups = {}
        for r in allrows:
            groups.setdefault(
                (r["direction"], r["kind"], r["t"] if r["kind"] == "fixed" else ""), []
            ).append(r)
        for (d, k, t), group in groups.items():
            record = dict(model=model, direction=d, kind=k, t=t, n=len(group))
            ids = np.array([index[r["image"]] for r in group])
            for field in ("maximum", "gate", "feature", "incoming", "active"):
                record[field] = sum(bool(r[field]) for r in group)
            for field in (
                "scores",
                "boxes",
                "winners",
                "members",
                "rank",
                "parent",
                "kept",
                "records",
                "restored",
            ):
                record[field] = sum(int(r[field]) for r in group)
            for suffix in ("50", "75"):
                for key in ("tp", "loss", "gain", "switch", "exact", "fp"):
                    column = key + suffix
                    values = numbers(group, column)
                    record[column] = int(values.sum())
                    totals = weights @ np.bincount(
                        ids, weights=values, minlength=len(index)
                    )
                    record[column + "_low"], record[column + "_high"] = np.percentile(
                        totals[1:], [2.5, 97.5]
                    )
                record["events" + suffix] = sum(
                    bool(int(r["loss" + suffix]) + int(r["gain" + suffix]))
                    for r in group
                )
            propagation.append(record)
    for name, data in (
        ("metrics", base),
        ("risk", risks),
        ("fixed", tests),
        ("propagation", propagation),
    ):
        table(out / (name + ".csv"), data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.folder, args.out)
