"""Reconstruct the post hoc results from public FP32 breakpoints."""

import unittest
from collections import Counter

import numpy as np

from blank_close import FULL, RESULTS, fit_cutoff, manifest, partitions, sweep
from blank_report import rows
from blank_rules import FLOOR, loss_cells, segments
from blank_run import ARMS

OUT = RESULTS / "closure"


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = rows(FULL / "breakpoints.csv")
        cls.indices = manifest()

    def test_ties_and_singleton_floor(self):
        scores = np.array([[FLOOR, -1, -1, -1], [0.5, -1, -1, 0.5]], np.float32)
        totals, peaks = sweep(scores.T)
        self.assertEqual(totals["ever_exception"], 1)
        self.assertEqual(totals["exception_width"], 0)
        self.assertEqual(len(peaks), 1)
        self.assertEqual(peaks[0]["upper"], FLOOR)
        self.assertEqual(peaks[0]["lower_closed"], 1)

    def test_public_sweep(self):
        summary, peaks = partitions(self.records, self.indices)
        for data, file in ((summary, "sweep.csv"), (peaks, "peaks.csv")):
            self.assertEqual(
                [{key: str(value) for key, value in row.items()} for row in data],
                rows(OUT / file),
            )
        widths = {
            (row["cohort"], float(row["iou"]), row["event"]): row
            for row in rows(FULL / "widths.csv")
            if row["category"] == "0"
        }
        for row in summary:
            for name, event in (("loss", "any"), ("exception", "exception")):
                original = widths[row["cohort"], row["iou"], event]
                self.assertEqual(row["ever_" + name], int(original["ever"]))
                self.assertAlmostEqual(
                    row[name + "_width"], float(original["width"]), places=10
                )

    def test_independent_event_counts(self):
        for iou in ("0.5", "0.75"):
            events = Counter()
            targets = np.array(
                [
                    [row["score_" + arm] for arm in ARMS]
                    for row in self.records
                    if self.indices[int(row["image"])] >= 64 and row["iou"] == iou
                ],
                np.float32,
            )
            for target in targets.astype(float):
                for lower, upper, closed, cell in segments(*target):
                    if cell != "01":
                        events[upper] += 1
                        if not closed:
                            events[lower] -= 1
            active = 0
            at_cut = {}
            for cut in sorted({*targets.ravel(), FLOOR, 1.0}, reverse=True):
                if cut >= FLOOR:
                    active += events[cut]
                    at_cut[cut] = active
            self.assertEqual(max(at_cut.values()), 11)
            peaks = [
                row
                for row in rows(OUT / "peaks.csv")
                if row["cohort"] == "R4936" and row["iou"] == iou
            ]
            self.assertEqual(
                {float(row["upper"]) for row in peaks},
                {cut for cut, count in at_cut.items() if count == 11},
            )
            for row in peaks:
                cells = loss_cells(targets.T, float(row["upper"]))
                self.assertEqual(
                    sum(cell.sum() for cell in cells.values()), int(row["losses"])
                )
                for key, values in cells.items():
                    self.assertEqual(values.sum(), int(row["cell_" + key]))
            tail = loss_cells(targets.T, 0.976387)
            self.assertEqual(sum(cell.sum() for cell in tail.values()), 1)
            self.assertFalse(tail["01"].any())

    def test_budget_whole_groups(self):
        scores = np.array([0.2, 0.3, 0.4, 0.4, 0.7, 0.8], np.float32)
        status = np.array([-1, 1, 0, 0, 1, 0])
        self.assertEqual(fit_cutoff(scores, status, 2), scores[4])
        self.assertEqual(fit_cutoff(scores, status, 3), scores[1])
        self.assertGreater(fit_cutoff(scores, status, 0), scores[-1])

    def test_held_out_ground_truth(self):
        budgets = rows(OUT / "budgets.csv")
        paired = {(row["method"], row["fold"]): row for row in rows(OUT / "paired.csv")}
        for fold, entry in enumerate(budgets):
            self.assertEqual(int(entry["fold"]), fold)
            training = sum(
                int(paired["Mask", str(other)]["fp"])
                for other in range(5)
                if other != fold
            )
            self.assertEqual(training, int(entry["budget"]))
            self.assertEqual(training, int(entry["spent"]))
        patterns = Counter()
        counts = Counter()
        methods = ("Mask", "Empty", "Adjusted", "Mask12")
        for row in self.records:
            if row["iou"] != "0.5":
                continue
            fold = self.indices[int(row["image"])] % 5
            locations = []
            for method, arm in zip(
                methods, ("0000", "1111", "1111", "0111"), strict=True
            ):
                cutoff = budgets[fold]["cutoff"] if method == "Adjusted" else 0.15
                hit = np.float32(row["score_" + arm]) >= np.float32(cutoff)
                locations.append(int(row["loc_" + arm]) if hit else -1)
            patterns[tuple(int(loc >= 0) for loc in locations)] += 1
            mask, empty = locations[:2]
            for method, loc in zip(methods, locations, strict=True):
                for group in (str(fold), "All"):
                    counts[method, group, "tp"] += loc >= 0
                    counts[method, group, "lost"] += mask >= 0 > loc
                    counts[method, group, "gained"] += loc >= 0 > mask
                    counts[method, group, "switched"] += (
                        min(loc, mask) >= 0 and loc != mask
                    )
                    counts[method, group, "recovered"] += min(loc, mask) >= 0 > empty
                    counts[method, group, "recovered_same"] += loc == mask >= 0 > empty
        for (method, group, key), value in counts.items():
            self.assertEqual(value, int(paired[method, group][key]))
        self.assertEqual(
            patterns,
            {
                tuple(int(row[key]) for key in methods): int(row["count"])
                for row in rows(OUT / "flows.csv")
            },
        )
        for method in methods:
            self.assertEqual(
                int(paired[method, "All"]["fp"]),
                sum(int(paired[method, str(fold)]["fp"]) for fold in range(5)),
            )
