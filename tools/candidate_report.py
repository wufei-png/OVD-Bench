"""Summarize returned-row interventions and freeze L4 sampling frames."""

import csv
from collections import Counter

import numpy as np

from candidate_replay import ARMS, OUT
from paired import table
from retention import class_cost, rows
from retention_inputs import frontier
from upgrade_policy import correction, cutoff, logit


def sampling(images):
    support = [r for r in rows("upgrade/support.csv") if r["iou"] == "50"]
    counts = Counter(int(r["image"]) for r in support if r["filled"] == "1")
    order = np.random.default_rng(11901).permutation(images)
    draw = {img: j for j, img in enumerate(order[:576])}
    selected = []
    for p, image in enumerate(images):
        j = draw.get(image, -1)
        if j >= 0 or image in counts or image == 211674:
            selected.append(
                dict(
                    position=p,
                    image=image,
                    parity=int(j >= 512),
                    population=int(0 <= j < 512),
                    draw_index=j,
                    target_gt=counts[image],
                    bus=int(image == 211674),
                )
            )
    table(OUT / "sample.csv", selected)
    return np.isin(images, list(counts))


def trace_losses(images, raw, data, category, score):
    """Account for each old hit lost at .15, allowing several boxes per GT."""
    positions = {image: p for p, image in enumerate(images)}
    counts = np.zeros((len(images), 91), dtype=int)
    np.add.at(counts, (data[:, 0], category), score >= np.float32(0.001))
    by_rank = np.full((len(images), 300), -1)
    by_rank[data[:, 0], data[:, 1]] = data[:, 2]
    assigned = {
        gt: (p, rank, within) for p, rank, within, gt in data[data[:, 3] > 0, :4]
    }
    with open("loss_support.csv") as stream:
        support = list(csv.DictReader(stream))
    assert len(support) == 2247
    for r in support:
        p = positions[int(r["image"])]
        r["category_n001"] = counts[p, int(r["category"])]
        assert int(r["filled"]) == int(raw[p, -1, 4] >= np.float32(0.001))
        rank = int(r["same_rank"])
        hit = assigned.get(int(r["gt"]))
        r["winning_rank_300"] = hit[1] if hit else -1
        for name, cut in (("15", 0.15), ("10", 0.10), ("001", 0.001), ("all", 0)):
            floor = np.float32(cut)
            if hit and hit[2] < 100 and raw[p, hit[1], 4] >= floor:
                reason = "matched"
            elif float(r["same_score"]) >= floor:
                assert rank >= 0 and by_rank[p, rank] >= 0
                reason = "trimmed" if by_rank[p, rank] >= 100 else "assignment"
            elif float(r["any_score"]) >= floor:
                reason = "other_label"
            else:
                reason = "no_box"
            r["status_" + name] = reason
    table(OUT / "loss_trace.csv", support)


def ceilings(arm, positions, categories, scores, matches, old):
    retained = np.isin(matches, list(old))
    for name, key in (
        ("global", categories * 0),
        ("class", categories),
        ("class_fold", categories * 5 + positions % 5),
    ):
        curves = []
        for k in np.unique(key[retained]):
            idx = key == k
            curves.append(
                np.array(
                    list(frontier(scores[idx & retained], scores[idx & (matches == 0)]))
                )
            )
        cost = class_cost(curves)
        yield dict(
            arm=arm,
            rule=name,
            reachable=len(cost) - 1,
            common=np.flatnonzero(cost <= 19034)[-1],
            fp90=cost[16048] if len(cost) > 16048 else "unreachable",
        )


def ap(labels, score, image, category, truth_cat, *, breakdown=False):
    # COCO accumulate concatenates stable per-image rankings in sorted image ID order.
    order = np.lexsort((image, -score, category))
    values = []
    for c in np.unique(truth_cat):
        hits = labels[order[category[order] == c]]
        n = np.count_nonzero(truth_cat == c)
        tp = np.cumsum(hits > 0, axis=0)
        precision = tp / np.maximum(1, np.cumsum(hits >= 0, axis=0))
        envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
        for j in range(10):
            indices = np.searchsorted(tp[:, j] / n, np.linspace(0, 1, 101))
            values.append(np.r_[envelope[:, j], 0][indices].mean())
    if breakdown:
        means = np.asarray(values).reshape(-1, 10).mean(0) * 100
        return [round(v, 6) for v in (means.mean(), means[0], means[5])]
    return np.mean(values) * 100


def class_rule(events):
    # Replay only the locked P0 class offsets and stored thresholds.
    base = events[(events[:, 0] == 1) & (events[:, 4] >= np.float32(0.1))]
    pos, cat = base[:, 1].astype(int), base[:, 2].astype(int)
    cuts = np.array([float(r["class"]) for r in rows("upgrade/cuts.csv")])
    biases = []
    for f in range(5):
        train = (pos % 5 != f) & (pos % 5 != (f + 1) % 5)
        biases.append(
            correction(
                cat, train & (base[:, 5] >= 0), base[:, 5] > 0, base[:, 4], 91, 50
            )
        )
    return np.array(biases), cuts


def policies(arm, score, position, category, within, match, old_fp, locked, thresholds):
    yield "floor", score >= np.float32(0.001), 100
    yield "floor300", score >= np.float32(0.001), 300
    if arm == "returned":
        yield "all", score >= 0, 100
        yield "all_300", score >= 0, 300
    for cut in (0.1, 0.15):
        yield str(cut), score >= np.float32(cut), 100
        yield f"{cut}_300", score >= np.float32(cut), 300
    eligible = (score >= np.float32(0.1)) & (within < 100)
    fold = position % 5
    bias, cuts = locked
    adjusted = 1 / (1 + np.exp(-logit(score.astype(float)) - bias[fold, category]))
    yield "locked_class", (score >= np.float32(0.1)) & (adjusted >= cuts[fold]), 100
    for kind in ("pooled", "oof"):
        group = fold if kind == "oof" else np.zeros_like(fold)
        levels = []
        for f in np.unique(group):
            train = eligible.copy()
            budget = len(old_fp)
            if kind == "oof":
                train &= fold != f
                budget = np.count_nonzero(old_fp % 5 != f)
            assert np.sum(train & (match == 0)) > budget
            boundary = cutoff(score, match == 0, train.astype(int), budget)
            levels.append(boundary)
            thresholds.append(
                dict(
                    arm=arm,
                    rule=kind,
                    fold=f if kind == "oof" else -1,
                    budget=budget,
                    cut=float(boundary),
                )
            )
        yield kind, score >= np.array(levels)[group], 100


def summarize():
    images = np.array([int(r["image"]) for r in rows("endpoints/geometry-0.15.csv")])
    target = sampling(images)
    gt = np.loadtxt(
        OUT.parent / "endpoints/gt-0.15.csv", delimiter=",", skiprows=1, dtype=int
    )
    cats = np.unique(gt[:, 1])
    with np.load("audit.npz") as cache:
        raw, events = cache["raw"], cache["events"]
    old_fp = events[(events[:, 0] == 0) & (events[:, 5] == 0), 1].astype(int)
    locked = class_rule(events)
    table(
        OUT / "capacity.csv",
        [
            dict(
                position=p,
                image=img,
                last=float(r[-1, 4]),
                n001=int(sum(r[:, 4] >= np.float32(0.001))),
                n10=int(sum(r[:, 4] >= np.float32(0.1))),
                n15=int(sum(r[:, 4] >= np.float32(0.15))),
            )
            for p, (img, r) in enumerate(zip(images, raw))
        ],
    )
    totals, thresholds, limits, changes, folds = [], [], [], [], []
    references = {}
    for arm in ARMS:
        data = np.load(arm + ".npy")
        position, rank, within = data[:, :3].T
        score = raw[position, rank, 4]
        category = cats[raw[position, rank, 5].astype(int)]
        if arm == "returned":
            trace_losses(images, raw, data, category, score)
        keys = position * 300 + rank
        for rule, mask, cap in policies(
            arm,
            score,
            position,
            category,
            within,
            data[:, 3],
            old_fp,
            locked,
            thresholds,
        ):
            sel = mask & (within < cap)
            if rule == "0.1":
                limits.extend(
                    ceilings(
                        arm,
                        position[sel],
                        category[sel],
                        score[sel],
                        data[sel, 3],
                        set(gt[gt[:, 3] >= 0, 2]),
                    )
                )
            average = ""
            if cap == 100 and rule not in ("floor", "all"):
                average = round(
                    ap(
                        data[sel, 3:],
                        score[sel],
                        images[position[sel]],
                        category[sel],
                        gt[:, 1],
                    ),
                    6,
                )
            for t, level in enumerate((50, 75)):
                old = set(gt[gt[:, 3 + 5 * t] >= 0, 2])
                label = data[:, 3 + 5 * t]
                valid = sel & (label > 0)
                false = sel & (label == 0)
                matches = dict(zip(label[valid], keys[valid]))
                fp = set(keys[false])
                baseline = {
                    "floor300": "floor",
                    "0.1_300": "0.1",
                    "0.15_300": "0.15",
                    "all": "floor",
                    "all_300": "floor",
                }.get(rule, rule)
                if arm == "returned" and rule == baseline:
                    references[rule, t] = matches, fp
                before, prev_fp = references[baseline, t]
                recovered = matches.keys() - before.keys()
                lost = before.keys() - matches.keys()
                switches = sum(
                    before[g] != matches[g] for g in before.keys() & matches.keys()
                )
                common = old & matches.keys()
                totals.append(
                    dict(
                        arm=arm,
                        rule=rule,
                        maxDets=cap,
                        iou=level,
                        ap=average,
                        alerts=mask.sum(),
                        trimmed=mask.sum() - sel.sum(),
                        ignored=sum(label[sel] < 0),
                        tp=len(matches),
                        fp=len(fp),
                        common=len(common),
                        old_lost=len(old) - len(common),
                        recovered=len(recovered),
                        reverse=len(lost),
                        old_recovered=len(old & recovered),
                        old_reverse=len(old & lost),
                        switches=switches,
                        added_fp=len(fp - prev_fp),
                        removed_fp=len(prev_fp - fp),
                    )
                )
                if arm != "returned" or rule != baseline:
                    for action, ids in (
                        ("save", old & recovered),
                        ("lose", old & lost),
                    ):
                        for g in sorted(ids):
                            key = matches[g] if action == "save" else before[g]
                            changes.append(
                                dict(
                                    arm=arm,
                                    rule=rule,
                                    iou=level,
                                    action=action,
                                    image=images[key // 300],
                                    gt=g,
                                    rank=key % 300,
                                )
                            )
                if rule in (
                    "oof",
                    "locked_class",
                    "floor",
                    "floor300",
                    "all",
                    "all_300",
                ):
                    for name, cohort in [
                        (str(f), position % 5 == f) for f in range(5)
                    ] + [
                        ("target", target[position]),
                        ("person", category == 1),
                        ("table", category == 67),
                    ]:
                        ids = set(label[valid & cohort])
                        folds.append(
                            dict(
                                arm=arm,
                                rule=rule,
                                iou=level,
                                group=name,
                                tp=len(ids),
                                fp=np.sum(false & cohort),
                                common=len(old & ids),
                                old_recovered=len(old & ids & recovered),
                            )
                        )
    table(OUT / "effects.csv", totals)
    table(OUT / "groups.csv", folds)
    table(OUT / "bounds.csv", limits)
    table(OUT / "cuts.csv", thresholds)
    table(OUT / "old_changes.csv", changes)


if __name__ == "__main__":
    summarize()
