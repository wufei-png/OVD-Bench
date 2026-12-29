"""Paired image-level effects, conditional on the frozen allocation and folds."""

import numpy as np

from candidate_dense import ARMS, LABEL, OUT
from candidate_effects import population
from candidate_report import class_rule
from paired import table
from retention import rows
from upgrade_policy import logit

METRICS = (
    "fp50",
    "tp50",
    "common50",
    "fp75",
    "tp75",
    "common75",
    "person_fp",
    "person_common",
    "table_fp",
    "table_common",
)


def training_cut(pos, score, negative, weights, budgets):
    # Descending score. Use the first overspending FP group and step back
    # to the last score present in this draw, excluding that entire tie.
    indices = np.flatnonzero(negative)
    edges = np.searchsorted(-score, -score[indices])
    cuts = []
    for w, budget in zip(weights, budgets, strict=True):
        fail = np.searchsorted(w[pos[indices]].cumsum(), budget, side="right")
        j = edges[fail] if fail < len(edges) else len(score)
        while j and not w[pos[j - 1]]:
            j -= 1
        cuts.append(score[j - 1] if j else np.inf)
    return np.array(cuts)


def evaluate(data, sample, old, truth, weights, locked):
    p, key = data[:, :2].astype(int).T
    score = data[:, 2]
    fold = p % 5
    cat = np.unique(truth[:, 1])[key % 80]
    y, z = data[:, [LABEL, LABEL + 5]].astype(int).T
    common = np.isin(y, old[old[:, 5] > 0, 5])
    strict = np.isin(z, old[old[:, 6] > 0, 6])
    flags = np.column_stack(
        (
            y == 0,
            y > 0,
            common,
            z == 0,
            z > 0,
            strict,
            (cat == 1) & (y == 0),
            (cat == 1) & common,
            (cat == 67) & (y == 0),
            (cat == 67) & common,
        )
    )
    if locked:
        bias, limits = locked
        keep = (score >= np.float32(0.1)) & (
            1 / (1 + np.exp(-logit(score) - bias[fold, cat])) >= limits[fold]
        )
        cuts = None
    else:
        cuts = []
        for f in range(5):
            train = fold != f
            spend = old[(old[:, 5] == 0) & (old[:, 1] % 5 != f), 1]
            cuts.append(
                training_cut(
                    p[train],
                    score[train],
                    y[train] == 0,
                    weights,
                    weights[:, spend].sum(1),
                )
            )
        cuts = np.array(cuts)
        assert cuts.min() > 0.08  # all refits are exact on this shorter prefix
        keep = score >= cuts[fold, 0]
    per_image = np.zeros((5000, len(METRICS)), int)
    np.add.at(per_image, p[keep], flags[keep])
    if cuts is None:
        return weights @ per_image, per_image
    totals = np.zeros((len(weights), len(METRICS)), int)
    for f in range(5):
        test = fold == f
        ends = np.searchsorted(-score[test], -cuts[f], side="right")
        test_pos = p[test]
        metrics = flags[test].astype(int)
        for j, stop in enumerate(ends):
            totals[j] += weights[j, test_pos[:stop]] @ metrics[:stop]
    np.testing.assert_array_equal(totals[0], per_image[sample].sum(0))
    return totals, per_image


def run():
    images, groups, truth, events = population()
    sample = groups["population"]
    n = len(sample)
    old = events[(events[:, 0] == 0) & np.isin(events[:, 1], sample)].astype(int)
    rng = np.random.default_rng(11903)
    weights = np.zeros((2001, 5000), np.int16)
    weights[0, sample] = 1
    for f in range(5):
        idx = sample[sample % 5 == f]
        weights[1:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1 / len(idx)), size=2000
        )
    assert np.all(weights.sum(1) == n)
    cap = weights[:, old[old[:, 5] == 0, 1]].sum(1)
    strict_cap = weights[:, old[old[:, 6] == 0, 1]].sum(1)
    total = weights[:, old[old[:, 5] > 0, 1]].sum(1)
    fixed = truth[
        np.isin(truth[:, 0], images[sample]) & (truth[:, 8] >= 0) & (truth[:, 18] >= 0),
        0,
    ]
    fixed_pos = {images[p]: p for p in sample}
    baseline = weights[:, [fixed_pos[i] for i in fixed]].sum(1)
    output = []
    paired = [dict(image=images[p], fold=p % 5) for p in sample]

    def record(arm, ref, metric, draws, se=""):
        low, high = np.percentile(draws[1:], [2.5, 97.5])
        output.append(
            dict(
                arm=arm,
                vs=ref,
                metric=metric,
                point=round(draws[0], 7),
                low=round(low, 7),
                high=round(high, 7),
                finite_se=se,
            )
        )

    expected = {
        (r["arm"], r["rule"], r["iou"]): r
        for r in rows("attribution/effects.csv")
        if r["group"] == "population" and r["cap"] == "100"
    }
    results = {}
    pooled = {}
    cache = {}
    for arm in [*ARMS, "class"]:
        source = "base" if arm == "class" else arm
        a = np.load("dense_" + source + ".npy")
        a = a[np.isin(a[:, 0], sample) & (a[:, 3] < 100)]
        a = a[np.argsort(-a[:, 2], kind="stable")]
        if source == "base" and arm != "class":
            raw = a
        if arm in ("base", "append", "delete_nms"):
            for t, level in enumerate((50, 75)):
                y = a[:, LABEL + 5 * t]
                labels = old[:, 5 + t]
                for name, mask in (
                    ("fp", y == 0),
                    ("tp", y > 0),
                    ("common", np.isin(y, labels[labels > 0])),
                ):
                    counts = np.bincount(a[mask, 0].astype(int), minlength=5000)
                    for r, value in zip(paired, counts[sample], strict=True):
                        r[f"{arm}_001_{name}{level}"] = value
        data = a[a[:, 2] >= 0.08]
        if arm in ("base", "delete_nms"):
            pos = data[:, 0].astype(int)
            y = data[:, LABEL]
            hit = np.isin(y, old[old[:, 5] > 0, 5])
            limits = training_cut(pos, data[:, 2], y == 0, weights, cap)
            assert limits.min() > 0.08
            pooled[arm] = np.array(
                [
                    w[pos[hit & (data[:, 2] >= cut)]].sum()
                    for w, cut in zip(weights, limits, strict=True)
                ]
            )
            assert pooled[arm][0] == int(expected[arm, "pooled", "50"]["common"])
        signature = (arm == "class", data.tobytes())
        if signature not in cache:
            cache[signature] = evaluate(
                data,
                sample,
                old,
                truth,
                weights,
                class_rule(events) if arm == "class" else None,
            )
        totals, per_image = cache[signature]
        results[arm] = totals
        for t, level in enumerate(("50", "75")):
            row = expected[source, "class" if arm == "class" else "oof", level]
            np.testing.assert_array_equal(
                totals[0, t * 3 : t * 3 + 3],
                [int(row[k]) for k in ("fp", "tp", "common")],
            )
        if arm in ("base", "delete_nms", "proxy_nms", "class"):
            for r, values in zip(paired, per_image[sample], strict=True):
                r.update({arm + "_" + k: v for k, v in zip(METRICS, values)})
        for j, k in enumerate(METRICS[:6]):
            record(arm, "base", k, totals[:, j] - results["base"][:, j])
        record(
            arm,
            "base",
            "common50_per_image",
            (totals[:, 2] - results["base"][:, 2]) / n,
        )
    primary = results["delete_nms"]
    record(
        "delete_nms",
        "base_pooled",
        "common50_per_image",
        (pooled["delete_nms"] - pooled["base"]) / n,
    )
    for other in ("class", "proxy_nms"):
        for j, k in enumerate(METRICS[:6]):
            record("delete_nms", other, k, primary[:, j] - results[other][:, j])
        record(
            "delete_nms",
            other,
            "common50_per_image",
            (primary[:, 2] - results[other][:, 2]) / n,
        )
    for k, draws in (
        ("fp50", primary[:, 0] - cap),
        ("tp50", primary[:, 1] - total),
        ("fp75", primary[:, 3] - strict_cap),
        ("common75", primary[:, 5] - baseline),
        ("micro50", 100 * primary[:, 2] / total),
    ):
        record("delete_nms", "gate", k, draws)
    for c, j in ((1, 6), (67, 8)):
        group = raw[np.unique(truth[:, 1])[raw[:, 1].astype(int) % 80] == c]
        pos = group[:, 0].astype(int)
        y = group[:, LABEL]
        limits = training_cut(pos, group[:, 2], y == 0, weights, primary[:, j])
        hit = np.isin(y, old[old[:, 5] > 0, 5])
        matched = np.array(
            [
                w[pos[hit & (group[:, 2] >= cut)]].sum()
                for w, cut in zip(weights, limits)
            ]
        )
        record("delete_nms", "matched", METRICS[j + 1], primary[:, j + 1] - matched)
    for arm in ("append", "delete_nms"):
        for metric in METRICS[:6]:
            diff = np.array(
                [r[arm + "_001_" + metric] - r["base_001_" + metric] for r in paired]
            )
            se = diff.std(ddof=1) * np.sqrt((1 - n / 5000) / n)
            record(
                arm,
                "base_001",
                metric + "_per_image",
                weights[:, sample] @ diff / n,
                round(se, 7),
            )
    table(OUT / "intervals.csv", output)
    table(OUT / "paired.csv", paired)


if __name__ == "__main__":
    run()
