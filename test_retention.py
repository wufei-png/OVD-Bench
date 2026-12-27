"""Check the FP envelope independently of the archive extraction path."""

import itertools
import unittest

import numpy as np

from tools.endpoint_budget import Study
from tools.retention import CURVES, class_cost
from tools.retention_inputs import frontier


class RetentionTest(unittest.TestCase):
    def test_whole_ties_and_free_hits(self):
        points = list(frontier([0.4, 0.7, 0.5, 0.5, 0.9], [0.6, 0.5, 0.5, 0.4]))
        self.assertEqual(points, [(2, 0), (4, 3), (5, 4)])
        self.assertEqual(list(frontier([], [0.5])), [])

    def test_minimum_cost_with_unattainable_exact_counts(self):
        classes = [
            [(2, 0), (4, 3), (5, 4)],
            [(3, 1), (4, 3)],
            [(1, 1), (4, 5)],
        ]
        choices = itertools.product(*[[(0, 0), *level] for level in classes])
        totals = []
        for selection in choices:
            hits, fp = zip(*selection)
            totals.append((sum(hits), sum(fp)))
        expected = [
            min(fp for hits, fp in totals if hits >= target)
            for target in range(max(hits for hits, _ in totals) + 1)
        ]
        np.testing.assert_array_equal(
            class_cost([np.array(level) for level in classes]), expected
        )

    def test_upgrade_prefixes_from_public_detections(self):
        study = Study()
        data = np.loadtxt(CURVES / "upgrade.csv", skiprows=1, delimiter=",", dtype=int)
        for cat in [0, *study.categories]:
            selected = (study.cat == cat) | (cat == 0)
            levels = study.score[selected]
            if not len(levels):
                continue
            common = np.cumsum(study.common[selected])
            false = np.cumsum(study.gt[selected] == 0)
            ends = np.flatnonzero(np.diff(levels, append=-1))
            # Below .15 another hit can arrive at the last published FP count.
            budgets = np.arange(false[-1])
            expected = np.r_[0, common[ends]][
                np.searchsorted(false[ends], budgets, side="right")
            ]
            pairs = data[(data[:, 0] == 50) & (data[:, 1] == cat)]
            actual = np.r_[0, pairs[:, 2]][
                np.searchsorted(pairs[:, 3], budgets, side="right")
            ]
            np.testing.assert_array_equal(actual, expected)
