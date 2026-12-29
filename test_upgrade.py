"""Public checks for the sealed upgrade study."""

import csv
import unittest
from collections import Counter

import numpy as np

from tools.upgrade_policy import MODES, OUT, Study, cutoff, isotonic


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


class UpgradeTest(unittest.TestCase):
    def test_cut_and_pool(self):
        score = np.array([0.9, 0.8, 0.8, 0.7])
        false = np.array([False, True, True, False])
        self.assertEqual(cutoff(score, false, np.ones(4), 1), 0.9)
        self.assertEqual(cutoff(score, false, np.array([1, 0, 1, 0]), 1), 0.8)
        fitted = isotonic(np.array([[1.0, 0.0, 1.0]]), np.array([[1.0, 3.0, 1.0]]))
        np.testing.assert_array_equal(fitted, [[0.25, 0.25, 1.0]])

    def test_rematch_after_skipping_winner(self):
        study = Study.__new__(Study)
        study.labels = np.array([[7, 0, -1], [7, -1, -1]])
        study.prev, study.next, study.group = np.array([[0, 1], [1, 2], [0, 0]])
        study.groups = [
            (np.arange(3), [[(0.8, 7)], [(0.6, 7), (0.9, -1)], [(0.8, -1)]])
        ]
        result = study.match(np.array([False, True, True]))
        np.testing.assert_array_equal(result, [[-2, 7, -1], [-2, -1, -1]])

    def test_public_ledgers(self):
        support = [r for r in read("support.csv") if r["iou"] == "50"]
        self.assertEqual(len(support), 480)
        self.assertEqual(sum(r["rank"] == "-1" for r in support), 452)
        self.assertEqual(sum(r["any_rank"] == "-1" for r in support), 423)
        positions = {
            r["image"]: i for i, r in enumerate(read("../endpoints/geometry-0.15.csv"))
        }
        totals = Counter()
        for row in read("hits.csv"):
            old = int(row["v8_location"]) >= 0
            fold = str(positions[row["image"]] % 5)
            for mode in MODES:
                hit = int(row[mode]) >= 0
                for key in (
                    ("all", "0"),
                    ("fold", fold),
                    ("category", row["category"]),
                ):
                    group = (mode, row["iou"], *key)
                    totals[group, "tp"] += hit
                    totals[group, "common"] += old and hit
                    totals[group, "old_tp"] += old
        points = {
            (r["policy"], r["metric"]): float(r["point"]) for r in read("intervals.csv")
        }
        for row in read("counts.csv"):
            group = tuple(row[k] for k in ("policy", "iou", "by", "group"))
            for field in ("old_tp", "tp", "common"):
                self.assertEqual(int(row[field]), totals[group, field])
            self.assertEqual(
                int(row["alerts"]),
                sum(int(row[k]) for k in ("fp", "tp", "ignored", "trimmed")),
            )
            if row["by"] == "all":
                for field in ("common", "fp"):
                    self.assertEqual(
                        int(row[field]), points[row["policy"], field + row["iou"]]
                    )
