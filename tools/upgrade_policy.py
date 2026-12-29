"""Nested CPU filtering on returned v1.17 rows."""

import json
import sys
import time
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.mask import iou

from open_runtime import ranked_rows
from paired import table
from val_score import restored

OUT = Path(__file__).resolve().parents[1] / "results/upgrade"
MODES = ("fixed", "global", "class", "monotone", "context")
CENTERS = np.arange(2, 20) * 0.05 + 0.025
FLOOR = 0.10


def features(raw, item, cats):
    rows = restored(ranked_rows(raw[None], 80, FLOOR), item, cats)
    result = np.empty((len(rows), 7), int)
    if rows:
        ranks = [r["location"] for r in rows]
        boxes = [r["bbox"] for r in rows]
        overlap = iou(boxes, boxes, [0] * len(rows))
        np.fill_diagonal(overlap, 0)
        labels = raw[ranks, 5]
        same = labels[:, None] == labels
        best = (same * overlap).max(axis=1)
        density = (overlap >= 0.3).sum(axis=1)
        for j, (rank, (x, y, w, h)) in enumerate(zip(ranks, boxes)):
            identical = (raw[:, :4] == raw[rank, :4]).all(axis=1)
            rival = raw[identical & (raw[:, 5] != labels[j]), 4].max(initial=0)
            gap = raw[rank, 4] - rival
            result[j] = (
                min(3, int(4 * (x + w / 2) / item["width"])),
                min(3, int(4 * (y + h / 2) / item["height"])),
                np.searchsorted(
                    [0.002, 0.01, 0.05, 0.2], w * h / (item["width"] * item["height"])
                ),
                np.searchsorted([0, 2, 7, 19, 49], rank),
                np.searchsorted([-0.1, 0, 0.05, 0.2, 0.5], gap),
                np.searchsorted([0, 0.25, 0.5, 0.75], best[j]),
                np.searchsorted([0, 1, 3, 7], density[j]),
            )
    return rows, result


def correction(group, weights, observed, expected, size, strength):
    def sums(x):
        return np.bincount(group, weights * x, minlength=size)

    mass = sums(1)
    mean = sums(expected) / np.maximum(1, mass)
    fitted = (sums(observed) + strength * mean) / (mass + strength)
    return logit(fitted) - logit(mean)


def logit(p):
    bounded = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(bounded / (1 - bounded))


def isotonic(success, mass):
    # Weighted pool-adjacent-violators on each category's score bins.
    curves = np.empty_like(success)
    for curve, hits, counts in zip(curves, success.tolist(), mass.tolist()):
        blocks = []
        for end, (n, d) in enumerate(zip(hits, counts), 1):
            while blocks and blocks[-1][0] * d > n * blocks[-1][1]:
                prev, total, _ = blocks.pop()
                n += prev
                d += total
            blocks.append((n, d, end))
        start = 0
        for n, d, end in blocks:
            curve[start:end] = n / d
            start = end
    return curves


def interpolate(curves, category, score):
    position = np.clip((score - CENTERS[0]) * 20, 0, len(CENTERS) - 1)
    left = np.minimum(position.astype(int), len(CENTERS) - 2)
    base = curves[category, left]
    return base + (position - left) * (curves[category, left + 1] - base)


def cells(score, context):
    band = np.searchsorted([0.15, 0.2, 0.3, 0.5, 0.7], score)
    return context + 6 * band[:, None]


def fit(category, score, context, labels, weights):
    bins = np.clip((score * 20).astype(int) - 2, 0, len(CENTERS) - 1)
    group = category * len(CENTERS) + bins
    groups = cells(score, context)
    curves = []
    offsets = []
    for target in labels:
        w = weights * (target >= 0)

        def sums(values):
            return np.bincount(group, w * values, minlength=91 * len(CENTERS)).reshape(
                91, -1
            )

        mass = sums(1)
        hits = sums(target > 0)
        pool = np.divide(
            hits.sum(0), mass.sum(0), out=CENTERS.copy(), where=mass.sum(0) > 0
        )
        curve = isotonic(hits + 50 * pool, mass + 50)
        curves.append(curve)
        mean = interpolate(curve, category, score)
        offsets.append([correction(g, w, target > 0, mean, 36, 20) for g in groups.T])
    bias = [
        correction(category, weights * (y >= 0), y > 0, score, 91, 50)
        for y in labels[:2]
    ]
    return np.array(bias), curves, np.array(offsets)


def predict(model, category, score, context, full=False):
    bias, curves, offsets = model
    group = cells(score, context)
    mono = np.array([interpolate(curve, category, score) for curve in curves])
    delta = offsets[:, np.arange(7), group].mean(axis=2)
    contextual = 1 / (1 + np.exp(-logit(mono) - 0.5 * delta))
    adjusted = 1 / (1 + np.exp(-logit(score) - bias[:, category]))
    if full:
        raw = np.stack([score, score])
        return np.array([raw, raw, adjusted, mono[:2], contextual[:2]])
    return np.array([adjusted[0], mono[0], contextual[2] / (1 - contextual[0])])


def cutoff(score, false, weights, budget):
    active = np.flatnonzero(weights)
    rows = active[np.argsort(-score[active])]
    costs = np.cumsum(weights[rows] * false[rows])
    over = np.searchsorted(costs, budget, side="right")
    if over < len(rows):
        over = np.searchsorted(-score[rows], -score[rows[over]])
    return score[rows[over - 1]] if over else np.inf


class Study:
    def __init__(self, cache):
        self.images = json.loads(Path("manifest.json").read_text())["images"]
        self.truth = COCO("instances_val2017.json")
        self.cats = sorted(self.truth.cats)
        with np.load(cache) as archive:
            self.raw = archive["raw"]
            events = archive["events"]
        self.old = events[events[:, 0] == 0].astype(int)
        self.fold = np.arange(len(self.images)) % 5
        rows = []
        positions = []
        contexts = []
        groups = {}
        for p, (raw, item) in enumerate(zip(self.raw, self.images, strict=True)):
            detections, context = features(raw, item, self.cats)
            for row in detections:
                groups.setdefault((p, row["category_id"]), []).append(len(rows))
                rows.append(row)
                positions.append(p)
            contexts.append(context)
        self.rows = rows
        self.pos = np.array(positions)
        self.category = np.array([r["category_id"] for r in rows])
        self.rank = np.array([r["location"] for r in rows])
        self.score = np.array([r["score"] for r in rows])
        self.context = np.vstack(contexts)
        self.lookup = np.full((5000, 300), -1)
        self.lookup[self.pos, self.rank] = np.arange(len(rows))
        subset = events[(events[:, 0] == 1) & (events[:, 4] >= np.float32(FLOOR))]
        indices = self.lookup[subset[:, 1].astype(int), subset[:, 3].astype(int)]
        assert np.all(indices >= 0)
        self.labels = np.full((2, len(rows)), -2)
        self.labels[:, indices] = subset[:, 5:].T
        self.reference = np.zeros(
            (2, max(g for g, a in self.truth.anns.items() if not a["iscrowd"]) + 1),
            bool,
        )
        for t in range(2):
            old = self.old[:, 5 + t]
            self.reference[t, old[old > 0]] = True
        self.targets = np.vstack(
            [
                self.labels,
                np.where(self.labels[0] < 0, -1, self.reference[0, self.labels[0]]),
            ]
        )
        self.prepare_matching(groups)

    def prepare_matching(self, groups):
        # Only a skipped predecessor within an image/category can change assignment.
        self.groups = []
        links = []
        for (p, c), indices in groups.items():
            if len(indices) < 2:
                continue
            anns = [
                a
                for a in self.truth.imgToAnns[self.images[p]["id"]]
                if a["category_id"] == c
            ]
            if not anns and len(indices) <= 100:
                continue
            crowd = [a["iscrowd"] for a in anns]
            overlaps = iou(
                [self.rows[i]["bbox"] for i in indices],
                [a["bbox"] for a in anns],
                crowd,
            )
            choices = []
            for j in range(len(indices)):
                eligible = np.flatnonzero(overlaps[j] >= 0.5) if anns else []
                ordered = sorted(
                    eligible, key=lambda k: (crowd[k], -overlaps[j, k], -k)
                )
                choices.append(
                    [
                        (overlaps[j, k], -1 if crowd[k] else anns[k]["id"])
                        for k in ordered
                    ]
                )
            links.extend((a, b, len(self.groups)) for a, b in zip(indices, indices[1:]))
            self.groups.append((np.array(indices), choices))
        self.prev, self.next, self.group = np.array(links).T

    def match(self, keep):
        result = np.where(keep, self.labels, -2)
        for key in np.unique(self.group[keep[self.next] & ~keep[self.prev]]):
            indices, choices = self.groups[key]
            accepted = np.flatnonzero(keep[indices])
            result[:, indices[accepted[100:]]] = -2
            for t, level in enumerate((0.5, 0.75)):
                used = set()
                for j in accepted[:100]:
                    gt = next(
                        (
                            g
                            for overlap, g in choices[j]
                            if overlap >= level and g not in used
                        ),
                        0,
                    )
                    result[t, indices[j]] = gt
                    if gt > 0:
                        used.add(gt)
        return result

    def policies(self, weights, details=False):
        keep = np.zeros((len(MODES), len(self.pos)), bool)
        keep[0] = self.score >= np.float32(0.15)
        models = []
        cuts = []
        old_fp = self.old[self.old[:, 5] == 0, 1]
        for f in range(5):
            test = self.fold == f
            tune = self.fold == (f + 1) % 5
            train = ~(test | tune)

            def budget(mask):
                return weights[old_fp[mask[old_fp]]].sum()

            outer = (weights * (~test))[self.pos] * (self.labels[0] != -2)
            global_cut = cutoff(self.score, self.labels[0] == 0, outer, budget(~test))
            # A crossing here makes every lower archived group infeasible.
            assert (outer * (self.labels[0] == 0)).sum() > budget(~test)
            held = test[self.pos]
            keep[1, held] = self.score[held] >= global_cut
            fit_rows = np.flatnonzero(train[self.pos] & (weights[self.pos] > 0))
            model = fit(
                self.category[fit_rows],
                self.score[fit_rows],
                self.context[fit_rows],
                self.targets[:, fit_rows],
                weights[self.pos[fit_rows]],
            )
            rows = np.flatnonzero((~train)[self.pos])
            values = predict(
                model, self.category[rows], self.score[rows], self.context[rows]
            )
            inner = (weights * tune)[self.pos[rows]] * (self.labels[0, rows] != -2)
            thresholds = [
                cutoff(v, self.labels[0, rows] == 0, inner, budget(tune))
                for v in values
            ]
            keep[2:, held] = values[:, held[rows]] >= np.array(thresholds)[:, None]
            if details:
                models.append(model)
                cuts.append([float(np.float32(0.15)), global_cut, *thresholds])
        return keep, models, cuts

    def constraints(self, kept, weights):
        # Fold totals, priority losses at equal class FP caps and pooled gain.
        old = self.old
        old_fold = self.fold[old[:, 1]]
        old_mass = weights[old[:, 1]]
        fold = self.fold[self.pos]
        mass = weights[self.pos]

        def total(mask):
            return np.bincount(fold, mass * mask, minlength=5)

        def reference(mask):
            return np.bincount(old_fold, old_mass * mask, minlength=5)

        old_tp = reference(old[:, 5] > 0)
        fp50 = reference(old[:, 5] == 0)
        fp75 = reference(old[:, 6] == 0)
        results = []
        priority = []
        for keep in kept:
            a, b = self.match(keep)
            common = self.reference[0, np.maximum(a, 0)]
            strict = self.reference[1, np.maximum(b, 0)]
            results.append(
                np.array(
                    [
                        total(a == 0),
                        total(a > 0),
                        total(common),
                        total(b == 0),
                        total(strict),
                    ]
                )
            )
            comparisons = []
            for c in (1, 67):
                rows = np.flatnonzero(self.category == c)
                cap = mass[rows[a[rows] == 0]].sum()
                base = self.labels[0, rows]
                cut = cutoff(
                    self.score[rows], base == 0, mass[rows] * (base != -2), cap
                )
                prefix = self.score[rows] >= cut
                matched = self.reference[0, np.maximum(base, 0)] & prefix
                comparisons.extend(
                    [
                        mass[rows] @ common[rows] - mass[rows] @ matched,
                        cap - mass[rows] @ (prefix & (base == 0)),
                    ]
                )
            priority.append(comparisons)
        totals = np.array(results)
        margins = np.stack(
            [
                fp50 - totals[:, 0],
                totals[:, 1] - old_tp,
                totals[:, 2] - 0.9 * old_tp,
                fp75 - totals[:, 3],
                totals[:, 4] - totals[0, 4],
                totals[:, 2] - totals[2, 2],
            ],
            axis=1,
        )
        return np.column_stack(
            [totals.sum(2), margins.sum(2), priority, margins.reshape(len(MODES), -1)]
        )


def draw(weights):
    keep, _, _ = study.policies(weights)
    return study.constraints(keep, weights)


def intervals():
    weights = np.ones(5000, int)
    point = draw(weights)
    rng = np.random.default_rng(11704)
    samples = (
        rng.multinomial(1000, np.full(1000, 0.001), size=(1000, 5))
        .transpose(0, 2, 1)
        .reshape(1000, 5000)
    )
    start = time.monotonic()
    with get_context("fork").Pool(6) as pool:
        draws = []
        for j, values in enumerate(pool.imap(draw, samples), 1):
            draws.append(values)
            if j % 100 == 0 or j == 6:
                print(j, time.monotonic() - start, file=sys.stderr)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    fields = ["fp50", "tp50", "common50", "fp75", "common75"]
    margins = [
        "fp50_room",
        "tp50_gain",
        "above90",
        "fp75_room",
        "vs_fixed75",
        "vs_class50",
    ]
    names = (
        fields + margins + ["person_gain", "person_slack", "table_gain", "table_slack"]
    )
    names += [f"{m}_{f}" for m in margins for f in range(5)]
    table(
        OUT / "intervals.csv",
        [
            dict(
                policy=mode,
                metric=name,
                point=round(point[i, j], 3),
                low=round(lo[i, j], 3),
                high=round(hi[i, j], 3),
            )
            for i, mode in enumerate(MODES)
            for j, name in enumerate(names)
        ],
    )


if __name__ == "__main__":
    with redirect_stdout(None):
        study = Study(sys.argv[1])
        if sys.argv[2] == "intervals":
            intervals()
