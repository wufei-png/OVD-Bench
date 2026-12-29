"""Fixed-floor, evaluator-cap and matched-budget effects on the frozen frames."""

import numpy as np

from candidate_dense import ARMS, PARENT, FLOORS, LABEL, OUT
from candidate_report import ap, class_rule
from paired import table
from retention import rows
from retention_inputs import frontier
from upgrade_policy import cutoff, logit


def population():
    sample = rows("candidates/sample.csv")
    images = np.zeros(5000, int)
    for r in sample:
        images[int(r["position"])] = int(r["image"])
    groups = {
        k: np.array([int(r["position"]) for r in sample if int(r[k])])
        for k in ("population", "target_gt")
    }
    truth = np.loadtxt(
        OUT.parent / "endpoints/gt-0.15.csv", delimiter=",", skiprows=1, dtype=int
    )
    events = np.load("audit.npz")["events"]
    return images, groups, truth, events


def rules(arm, p, score, category, within, false, group, old, locked, cuts):
    for floor in FLOORS:
        mask = score >= np.float32(floor)
        yield str(floor), mask, 100
        yield str(floor), mask, 0
    if group != "population":
        return
    fold = p % 5
    for name in ("pooled", "oof"):
        limit = []
        for f in range(5) if name == "oof" else [-1]:
            budget = np.sum((old[:, 5] == 0) & (old[:, 1] % 5 != f))
            train = (within < 100) & (fold != f)
            cut = cutoff(score, false, train.astype(int), budget)
            limit.append(cut)
            cuts.append(
                dict(
                    arm=arm,
                    rule=name,
                    fold=f,
                    cap=budget,
                    cut=cut,
                    spent=np.sum(train & false & (score >= cut)),
                )
            )
        yield name, score >= np.array(limit)[fold if name == "oof" else 0], 100
    if arm == "base":
        bias, thresholds = locked
        adjusted = 1 / (1 + np.exp(-logit(score) - bias[fold, category]))
        yield "class", (score >= np.float32(0.1)) & (adjusted >= thresholds[fold]), 100


def counts(index, mask):
    return np.bincount(index[mask], minlength=91)


def compare(before, now, reference):
    a, x = before
    b, y = now
    gained = b.keys() - a.keys()
    lost = a.keys() - b.keys()
    return dict(
        recovered=len(gained),
        reverse=len(lost),
        old_recovered=len(gained & reference),
        old_reverse=len(lost & reference),
        switches=sum(a[g] != b[g] for g in a.keys() & b.keys()),
        added_fp=len(np.setdiff1d(y, x, assume_unique=True)),
        removed_fp=len(np.setdiff1d(x, y, assume_unique=True)),
        net_fp=len(y) - len(x),
    )


def summary():
    images, groups, truth, events = population()
    cats = np.unique(truth[:, 1])
    positions = {image: p for p, image in enumerate(images) if image}
    locked = class_rule(events)
    totals, changes, breakdown, cuts, curves, priority = [], [], [], [], [], []
    fp_masks = {}
    for group, sample in groups.items():
        gt = truth[np.isin(truth[:, 0], images[sample])]
        old = events[(events[:, 0] == 0) & np.isin(events[:, 1], sample)].astype(int)
        oldpos, oldcat = old[:, [1, 2]].T
        truthpos = np.array([positions[i] for i in gt[:, 0]])
        refs = {}
        for arm in sorted(ARMS, key=lambda a: a == "delete_nms"):
            data = np.load("dense_" + arm + ".npy")
            data = data[np.isin(data[:, 0], sample)]
            p, key, within = data[:, [0, 1, 3]].astype(int).T
            score = data[:, 2]
            category = cats[key % 80]
            uid = p * 3000000 + key
            labels = data[:, LABEL:].astype(int)
            if arm == "base":
                original = p, category, score, within, labels[:, 0]
            for rule, mask, cap in rules(
                arm,
                p,
                score,
                category,
                within,
                labels[:, 0] == 0,
                group,
                old,
                locked,
                cuts,
            ):
                valid = mask & (within < cap) if cap else mask
                aps = (
                    ap(
                        labels[valid],
                        score[valid],
                        images[p[valid]],
                        category[valid],
                        gt[:, 1],
                        breakdown=True,
                    )
                    if cap
                    else ("", "", "")
                )
                for t, level in enumerate((50, 75)):
                    info = dict(group=group, arm=arm, rule=rule, cap=cap, iou=level)
                    y = labels[:, 5 * t]
                    old_hit = old[:, 5 + t] > 0
                    old_fp = old[:, 5 + t] == 0
                    reference = set(old[old_hit, 5 + t])
                    assert reference == set(gt[gt[:, 3 + 5 * t] >= 0, 2])
                    common = np.isin(y, list(reference))
                    tp = valid & (y > 0)
                    fp = valid & (y == 0)
                    kept = common & valid
                    hits = dict(zip(y[tp], uid[tp]))
                    assert len(hits) == tp.sum()
                    now = (hits, uid[fp])
                    refs[arm, rule, cap, level] = now
                    before = "oof" if rule == "class" else rule
                    parent = (
                        arm.removesuffix("_nms")
                        if arm.endswith("_nms")
                        else PARENT[arm]
                    )
                    comparisons = [("base", before, 100)]
                    if not cap:
                        comparisons.append(("base", before, 0))
                    comparisons.append((parent, before, cap))
                    if not cap:
                        comparisons.append((arm, before, 100))
                    if arm == "delete_nms" and rule == "oof":
                        comparisons.extend(
                            [("base", "class", 100), ("proxy_nms", "oof", 100)]
                        )
                    for a, r, n in dict.fromkeys(comparisons):
                        diff = compare(refs[a, r, n, level], now, reference)
                        changes.append(dict(**info, vs=a, vs_rule=r, vs_cap=n, **diff))
                        if (
                            arm == "append"
                            and a == "base"
                            and cap
                            and rule in ("0.001", "0.1", "0.15")
                        ):
                            assert not diff["reverse"] and not diff["removed_fp"]
                            if rule != "0.001":
                                assert not any(diff.values())
                    den = counts(oldcat, old_hit)
                    num = counts(category, kept)
                    supported = den > 0
                    totals.append(
                        dict(
                            **info,
                            alerts=mask.sum(),
                            trimmed=mask.sum() - valid.sum(),
                            ignored=np.sum(valid & (y < 0)),
                            duplicates=int(data[valid, 4 + t].sum()),
                            tp=tp.sum(),
                            fp=fp.sum(),
                            old=old_hit.sum(),
                            budget=old_fp.sum(),
                            common=kept.sum(),
                            micro=round(100 * kept.sum() / den.sum(), 6),
                            classes=supported.sum(),
                            macro=round(
                                100 * np.mean(num[supported] / den[supported]), 6
                            ),
                            ap=aps[0],
                            ap50=aps[1],
                            ap75=aps[2],
                        )
                    )
                    for name, idx, prior, gt_group, keys in (
                        ("fold", p % 5, oldpos % 5, truthpos % 5, range(5)),
                        ("category", category, oldcat, gt[:, 1], cats),
                    ):
                        vectors = [
                            counts(prior, old_hit),
                            counts(prior, old_fp),
                            counts(idx, tp),
                            counts(idx, fp),
                            counts(idx, kept),
                            counts(
                                gt_group,
                                (gt[:, 3 + 5 * t] >= 0) & (gt[:, 13 + 5 * t] >= 0),
                            ),
                        ]
                        for k in keys:
                            breakdown.append(
                                dict(
                                    **info,
                                    by=name,
                                    key=k,
                                    old=vectors[0][k],
                                    budget=vectors[1][k],
                                    tp=vectors[2][k],
                                    fp=vectors[3][k],
                                    common=vectors[4][k],
                                    fixed=vectors[5][k],
                                )
                            )
                    if group == "population" and t == 0 and rule == "oof":
                        for h, cost in frontier(
                            score[common & (within < 100)],
                            score[(y == 0) & (within < 100)],
                        ):
                            curves.append(dict(arm=arm, common=h, fp=cost))
                        for c in (1, 67):
                            _, cat0, score0, w0, y0 = original
                            pool = (cat0 == c) & (w0 < 100)
                            budget = np.sum(fp & (category == c))
                            cut = cutoff(score0, y0 == 0, pool.astype(int), budget)
                            accepted = pool & (score0 >= cut)
                            priority.append(
                                dict(
                                    arm=arm,
                                    category=c,
                                    budget=budget,
                                    common=num[c],
                                    cut=cut,
                                    spent=np.sum(accepted & (y0 == 0)),
                                    baseline=np.sum(
                                        accepted & np.isin(y0, list(reference))
                                    ),
                                )
                            )
                    column = rule if cap else "tail_" + rule
                    fp_masks[group, arm, column, level] = uid[fp]
        if group == "population":
            old_hits(gt, refs)
    for name, records in (
        ("effects", totals),
        ("changes", changes),
        ("groups", breakdown),
        ("priority", priority),
        ("curves", curves),
        ("cuts", cuts),
    ):
        table(OUT / (name + ".csv"), records)
    false_pairs(images, fp_masks)


def old_hits(gt, refs):
    ledger = []
    for record in gt:
        image, category, ident = record[:3]
        for level, index in ((50, 3), (75, 8)):
            if record[index] < 0:
                continue
            row = dict(image=image, category=category, gt=ident, iou=level)
            for arm, rule in (
                ("base", "oof"),
                ("delete_nms", "oof"),
                ("proxy_nms", "oof"),
                ("base", "class"),
                ("base", "pooled"),
                ("delete_nms", "pooled"),
            ):
                hits, _ = refs[arm, rule, 100, level]
                row[arm + "_" + rule] = hits[ident] % 3000000 if ident in hits else -1
            ledger.append(row)
    table(OUT / "old.csv", ledger)


def false_pairs(images, masks):
    """Store each false ID once, indexing its vector of decoder memberships."""
    # Bits encode 24 arms. Intersect with either frame before differencing.
    keys = np.unique(
        np.concatenate([v for (g, a, r, t), v in masks.items() if r == "tail_0.001"])
    )
    columns = [
        "tail_0.001",
        "tail_0.1",
        "tail_0.15",
        "0.001",
        "0.1",
        "0.15",
        "oof",
        "pooled",
        "class",
    ]
    matrix = np.zeros((len(keys), 2 * len(columns)), np.uint32)
    for (_, arm, rule, level), ids in masks.items():
        j = columns.index(rule) + (level == 75) * len(columns)
        indices = np.searchsorted(keys, ids)
        assert np.array_equal(keys[indices], ids)
        matrix[indices, j] |= 1 << ARMS.index(arm)
    unique, index = np.unique(matrix, axis=0, return_inverse=True)
    names = [f"{rule}_{level}" for level in (50, 75) for rule in columns]
    table(
        OUT / "patterns.csv",
        [
            dict(pattern=i, **dict(zip(names, values)))
            for i, values in enumerate(unique)
        ],
    )
    parts = []
    for group in np.split(
        np.arange(len(keys)), np.flatnonzero(np.diff(keys // 3000000)) + 1
    ):
        p = keys[group[0]] // 3000000
        pairs = " ".join(
            f"{k}:{v}" for k, v in zip(keys[group] % 3000000, index[group])
        )
        parts.append(dict(image=images[p], pairs=pairs))
    table(OUT / "false.csv", parts)


if __name__ == "__main__":
    summary()
