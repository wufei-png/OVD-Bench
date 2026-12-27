"""Audit accepted sets with historical COCOeval and publish held-out diagnostics."""

import csv
import sys
import time
from contextlib import redirect_stdout

import numpy as np
from pycocotools.mask import iou

from open_runtime import ranked_rows
from paired import table
from val_score import restored, evaluate, metrics
from upgrade_policy import (
    Study,
    MODES,
    OUT,
    predict,
    features,
    FLOOR,
    interpolate,
    logit,
)


def replay(study, keep):
    predictions = []
    for p, (raw, item) in enumerate(zip(study.raw, study.images)):
        selected = ranked_rows(raw[None], 80, FLOOR)
        index = study.lookup[p, selected[:, 0].astype(int)]
        predictions.extend(
            restored(selected[(index >= 0) & keep[index]], item, study.cats)
        )
    ids = [item["id"] for item in study.images]
    assert len(predictions) == keep.sum()
    metric = evaluate(study.truth, ids, study.cats, predictions)
    result = np.full_like(study.labels, -2)
    quality = np.zeros_like(result, float)
    position = {image: p for p, image in enumerate(ids)}
    for rec in metric.evalImgs:
        if rec is None:
            continue
        labels = np.where(rec["dtIgnore"], -1, rec["dtMatches"]).astype(int)
        for j, ident in enumerate(rec["dtIds"]):
            row = metric.cocoDt.anns[ident]
            k = study.lookup[position[row["image_id"]], row["location"]]
            for t, offset in enumerate([0, 5]):
                gt = labels[offset, j]
                result[t, k] = gt
                if gt > 0:
                    quality[t, k] = iou(
                        [row["bbox"]], [study.truth.anns[gt]["bbox"]], [0]
                    )[0, 0]
    np.testing.assert_array_equal(result, study.match(keep))
    return result, quality, metrics(metric)


def reliability(study, mode, scope, probability, labels, quality):
    sizes = np.array([r["bbox"][2] * r["bbox"][3] for r in study.rows])
    for t, level in enumerate((50, 75)):
        valid = labels[t] >= 0
        outcomes = (labels[t] > 0).astype(float)
        p = probability[t]
        for name, groups in [
            ("all", np.zeros(len(p), int)),
            ("score", np.minimum(9, (p * 10).astype(int))),
            ("area", np.searchsorted([32**2, 96**2], sizes)),
            ("category", study.category),
        ]:

            def sums(values):
                return np.bincount(groups, weights=valid * values)

            count = sums(1)
            stats = [
                sums(x) for x in (p, outcomes, (p - outcomes) ** 2, abs(p - quality[t]))
            ]
            for group in np.flatnonzero(count):
                values = [round(x[group] / count[group], 7) for x in stats]
                yield dict(
                    policy=mode,
                    population=scope,
                    iou=level,
                    by=name,
                    group=group,
                    n=int(count[group]),
                    prediction=values[0],
                    observed=values[1],
                    brier=values[2],
                    iou_mae=values[3],
                )


def counts(study, mode, keep, labels):
    old = study.old
    for t, level in enumerate((50, 75)):
        before = old[:, 5 + t]
        after = labels[t]
        common = study.reference[t, np.maximum(after, 0)]
        for name, groups, reference in [
            ("all", np.zeros_like(after), np.zeros_like(before)),
            ("fold", study.fold[study.pos], study.fold[old[:, 1]]),
            ("category", study.category, old[:, 2]),
        ]:
            for key in study.cats if name == "category" else np.unique(groups):
                chosen = groups == key
                base = before[reference == key]
                tp = np.sum(chosen & (after > 0))
                shared = np.sum(chosen & common)
                old_tp = np.sum(base > 0)
                yield dict(
                    policy=mode,
                    iou=level,
                    by=name,
                    group=key,
                    old_tp=old_tp,
                    old_fp=np.sum(base == 0),
                    tp=tp,
                    fp=np.sum(chosen & (after == 0)),
                    common=shared,
                    lost=old_tp - shared,
                    gained=tp - shared,
                    alerts=np.sum(chosen & keep),
                    ignored=np.sum(chosen & (after == -1)),
                    trimmed=np.sum(chosen & keep & (after == -2)),
                )


def report(study):
    keep, models, cuts = study.policies(np.ones(5000, int), True)
    with (OUT.parent / "endpoints/budget/folds.csv").open() as stream:
        expected = [
            float(r["threshold"])
            for r in csv.DictReader(stream)
            if r["mode"] == "oof_fp"
        ]
    np.testing.assert_array_equal(np.array(cuts)[:, 1], expected)
    table(
        OUT / "cuts.csv",
        [dict(fold=f, **dict(zip(MODES, row))) for f, row in enumerate(cuts)],
    )
    probabilities = np.zeros((len(MODES), 2, len(study.pos)))
    for f, model in enumerate(models):
        rows = study.fold[study.pos] == f
        probabilities[:, :, rows] = predict(
            model, study.category[rows], study.score[rows], study.context[rows], True
        )
    base, localization, _ = replay(study, np.ones(len(study.pos), bool))
    np.testing.assert_array_equal(base, study.labels)
    calibration = []
    totals = []
    aps = []
    matches = {}
    for mode, accepted, prob in zip(MODES, keep, probabilities):
        labels, quality, ap = replay(study, accepted)
        matches[mode] = [
            {gt: study.rank[j] for j, gt in enumerate(y) if gt > 0} for y in labels
        ]
        switches = [
            sum(g in old and r != old[g] for g, r in curr.items())
            for old, curr in zip(matches["fixed"], matches[mode])
        ]
        aps.append(
            dict(
                policy=mode,
                **ap,
                coverage=accepted.mean(),
                switches50=switches[0],
                switches75=switches[1],
            )
        )
        totals.extend(counts(study, mode, accepted, labels))
        calibration.extend(reliability(study, mode, "common", prob, base, localization))
        calibration.extend(reliability(study, mode, "accepted", prob, labels, quality))
    table(OUT / "ap.csv", aps)
    table(OUT / "counts.csv", totals)
    table(OUT / "reliability.csv", calibration)
    ledger = []
    for t, level in enumerate((50, 75)):
        reference = {row[5 + t]: row[3] for row in study.old if row[5 + t] > 0}
        for g in sorted(set(reference).union(*(m[t] for m in matches.values()))):
            ann = study.truth.anns[g]
            ledger.append(
                dict(
                    iou=level,
                    image=ann["image_id"],
                    category=ann["category_id"],
                    gt=g,
                    v8_location=reference.get(g, -1),
                    **{mode: m[t].get(g, -1) for mode, m in matches.items()},
                )
            )
    table(OUT / "hits.csv", ledger)


def benchmark(study):
    masks, models, cuts = study.policies(np.ones(5000, int), True)
    samples = []
    for repeat in range(3):
        for p, (raw, item) in enumerate(zip(study.raw, study.images)):
            f = p % 5
            model = models[f]
            for i in np.roll(np.arange(len(MODES)), (repeat + p) % len(MODES)):
                start = time.perf_counter_ns()
                cut = cuts[f][i]
                if i < 2:
                    accepted = restored(
                        ranked_rows(raw[None], 80, cut), item, study.cats
                    )
                elif i < 4:
                    rows = ranked_rows(raw[None], 80, FLOOR)
                    score = rows[:, 2].astype(float)
                    cat = np.asarray(study.cats)[rows[:, 1].astype(int)]
                    if i == 2:
                        value = 1 / (1 + np.exp(-logit(score) - model[0][0, cat]))
                    else:
                        value = interpolate(model[1][0], cat, score)
                    accepted = restored(rows[value >= cut], item, study.cats)
                else:
                    rows, context = features(raw, item, study.cats)
                    cat = np.array([r["category_id"] for r in rows], int)
                    score = np.array([r["score"] for r in rows])
                    value = predict(model, cat, score, context)[2]
                    accepted = [r for r, v in zip(rows, value) if v >= cut]
                elapsed = time.perf_counter_ns() - start
                if repeat:
                    samples.append(
                        dict(round=repeat, position=p, policy=MODES[i], ns=elapsed)
                    )
                indices = study.lookup[p]
                expected = np.flatnonzero((indices >= 0) & masks[i, indices])
                np.testing.assert_array_equal(
                    [r["location"] for r in accepted], expected
                )
    table(OUT / "host.csv", samples)


if __name__ == "__main__":
    with redirect_stdout(None):
        study = Study(sys.argv[1])
        if sys.argv[2] == "report":
            report(study)
        elif sys.argv[2] == "time":
            benchmark(study)
