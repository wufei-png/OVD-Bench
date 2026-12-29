"""Post hoc category budgets. Use the sealed CPU replay scratch directory."""

import numpy as np
from candidate_report import class_rule
from candidate_replay import OUT
from paired import table
from retention import rows
from upgrade_policy import logit


def compare():
    with np.load("audit.npz") as archive:
        events, raw = archive["events"], archive["raw"]
    old = events[(events[:, 0] == 0) & (events[:, 5] > 0)].astype(int)
    bias, cuts = class_rule(events)
    cats = np.unique(
        np.loadtxt(
            OUT.parent / "endpoints/gt-0.15.csv", delimiter=",", skiprows=1, dtype=int
        )[:, 1]
    )
    combined = np.array(
        [
            float(r["cut"])
            for r in rows("candidates/cuts.csv")
            if r["arm"] == "geometry_nms" and r["rule"] == "oof"
        ]
    )
    records = []
    for arm in ("returned", "geometry_nms"):
        data = np.load(arm + ".npy")
        p, r, w, y = data[:, :4].T
        score = raw[p, r, 4].astype(float)
        category = cats[raw[p, r, 5].astype(int)]
        eligible = (w < 100) & (score >= np.float32(0.10))
        if arm == "returned":
            keep = (
                1 / (1 + np.exp(-logit(score) - bias[p % 5, category])) >= cuts[p % 5]
            )
        else:
            keep = score >= combined[p % 5]
        records.append(
            (
                category[eligible],
                p[eligible],
                score[eligible],
                y[eligible],
                keep[eligible],
            )
        )
    rng = np.random.default_rng(11904)
    draws = rng.multinomial(1000, np.full(1000, 0.001), size=(1000, 5))
    weights = np.vstack(
        [np.ones(5000, int), draws.transpose(0, 2, 1).reshape(1000, 5000)]
    ).astype(np.int16)
    output = []
    counts = []
    for c in cats:
        positions, ids = old[old[:, 2] == c][:, [1, 5]].T
        total = weights[:, positions].sum(1)
        values = [total]
        caps = []
        sets = []
        curves = []
        for category, pos, score, label, keep in records:
            rows_c = category == c
            hit = rows_c & np.isin(label, ids)
            false = rows_c & (label == 0)
            sets.append(set(label[hit & keep]))
            caps.append(weights[:, pos[false & keep]].sum(1))
            values.extend([weights[:, pos[hit & keep]].sum(1), caps[-1]])
            idx = np.flatnonzero(hit | false)
            idx = idx[np.argsort(-score[idx])]
            curves.append(
                (pos[idx], false[idx], np.flatnonzero(np.diff(score[idx], append=-1)))
            )
        # Common support at the smaller observed spend, also bounded by
        # each decoder's entire available .10 FP supply.
        supply = [weights[:, pos[false]].sum(1) for pos, false, _ in curves]
        shared = np.minimum.reduce([*caps, *supply])
        for cap in [*caps, shared]:
            for pos, false, ends in curves:
                # Exact tied-group maximum at each draw's realized class FP cap.
                h = np.zeros(len(cap), int)
                cost = np.zeros(len(cap), int)
                for start in range(0, len(cap), 40):
                    sl = slice(start, start + 40)
                    mass = weights[sl][:, pos]
                    fp = np.cumsum(mass * false, axis=1, dtype=np.int32)[:, ends]
                    hits = np.cumsum(mass * (~false), axis=1, dtype=np.int32)[:, ends]
                    index = np.sum(fp <= cap[sl, None], axis=1) - 1
                    ok = index >= 0
                    h[sl][ok] = hits[ok, index[ok]]
                    cost[sl][ok] = fp[ok, index[ok]]
                values.extend([h, cost])
        for a, b in ((1, 0), (0, 1)):
            values.append(
                weights[:, positions[np.isin(ids, list(sets[a] - sets[b]))]].sum(1)
            )
        names = [
            "old",
            "class_hits",
            "class_fp",
            "both_hits",
            "both_fp",
            "raw_at_class",
            "raw_cost_class",
            "both_at_class",
            "both_cost_class",
            "raw_at_both",
            "raw_cost_both",
            "both_at_both",
            "both_cost_both",
            "raw_shared",
            "raw_cost_shared",
            "both_shared",
            "both_cost_shared",
            "saved",
            "lost",
        ]
        output.append(dict(category=c, **dict(zip(names, [v[0] for v in values]))))
        counts.append(values)
    table(OUT / "transfer.csv", output)
    matrix = np.array(counts).transpose(1, 2, 0)
    total = matrix[0]

    def rates(x):
        return (
            100 * x.sum(1) / total.sum(1),
            100
            * np.divide(x, total, out=np.zeros_like(x, float), where=total > 0).sum(1)
            / (total > 0).sum(1),
        )

    stats = []
    for label, x in (
        ("class", matrix[1]),
        ("both", matrix[3]),
        ("delta", matrix[3] - matrix[1]),
        ("selection_class", matrix[7] - matrix[5]),
        ("selection_both", matrix[11] - matrix[9]),
        ("allocation_raw", matrix[9] - matrix[5]),
        ("allocation_both", matrix[11] - matrix[7]),
        ("selection_shared", matrix[15] - matrix[13]),
        ("saved", matrix[17]),
        ("lost", matrix[18]),
    ):
        for metric, y in zip(("hits", "micro_pp", "macro_pp"), (x.sum(1), *rates(x))):
            low, high = np.percentile(y[1:], [2.5, 97.5])
            stats.append(
                dict(
                    contrast=label,
                    metric=metric,
                    point=round(y[0], 6),
                    low=round(low, 6),
                    high=round(high, 6),
                )
            )
    table(OUT / "transfer_intervals.csv", stats)


if __name__ == "__main__":
    compare()
