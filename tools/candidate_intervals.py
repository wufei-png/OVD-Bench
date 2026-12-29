"""Paired refits for the four global budget controls only."""

import numpy as np

from candidate_replay import ARMS, OUT
from paired import table
from retention import rows


def sample_arm(arm, raw, reference, weights, budgets):
    data = np.load(arm + ".npy")
    score = raw[data[:, 0], data[:, 1], 4]
    valid = (data[:, 2] < 100) & (score >= np.float32(0.10))
    data, score = data[valid], score[valid]
    order = np.argsort(-score, kind="stable")
    pos, first, second = data[order][:, [0, 3, 8]].T
    score = score[order]
    results = np.zeros((len(weights), 5), int)
    for f in range(5):
        test = pos % 5 == f
        p = pos[test]
        values = score[test]
        labels = np.stack(
            [
                first[test] == 0,
                first[test] > 0,
                np.isin(first[test], reference[0]),
                second[test] == 0,
                np.isin(second[test], reference[1]),
            ]
        )
        train = pos[~test]
        levels = score[~test]
        negative = first[~test] == 0
        for j, w in enumerate(weights):
            mass = w[train]
            over = np.searchsorted(
                np.cumsum(mass * negative), budgets[j, f], side="right"
            )
            assert over < len(train)
            # Complete tied groups. Skip unsampled observations at the boundary.
            boundary = np.searchsorted(-levels, -levels[over])
            while boundary and not mass[boundary - 1]:
                boundary -= 1
            assert boundary
            retained = np.searchsorted(-values, -levels[boundary - 1], side="right")
            results[j] += labels[:, :retained] @ w[p[:retained]]
    return results


def run():
    with np.load("audit.npz") as archive:
        raw, events = archive["raw"], archive["events"]
    old = events[events[:, 0] == 0].astype(int)
    reference = [old[old[:, j] > 0, j] for j in (5, 6)]
    rng = np.random.default_rng(11902)
    draws = rng.multinomial(1000, np.full(1000, 0.001), size=(1000, 5))
    weights = np.vstack(
        [np.ones(5000, int), draws.transpose(0, 2, 1).reshape(1000, 5000)]
    )
    fp = np.bincount(old[old[:, 5] == 0, 1], minlength=5000)
    budgets = weights @ (fp[:, None] * (np.arange(5000)[:, None] % 5 != np.arange(5)))
    point = {
        (r["arm"], r["iou"]): r
        for r in rows("candidates/effects.csv")
        if r["rule"] == "oof"
    }
    summary = []
    for arm in ARMS:
        totals = sample_arm(arm, raw, reference, weights, budgets)
        primary, strict = point[arm, "50"], point[arm, "75"]
        expected = [
            primary["fp"],
            primary["tp"],
            primary["common"],
            strict["fp"],
            strict["common"],
        ]
        np.testing.assert_array_equal(totals[0], np.array(expected, int))
        if arm == "returned":
            baseline = totals
        for j, metric in enumerate(("fp50", "tp50", "common50", "fp75", "common75")):
            delta = totals[:, j] - baseline[:, j]
            low, high = np.percentile(delta[1:], [2.5, 97.5])
            summary.append(
                dict(
                    arm=arm,
                    metric=metric,
                    delta=delta[0],
                    low=round(low, 3),
                    high=round(high, 3),
                )
            )
    table(OUT / "intervals.csv", summary)


if __name__ == "__main__":
    run()
