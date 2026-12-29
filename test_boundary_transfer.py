"""Fixtures for the two-checkpoint transfer protocol."""

import unittest

import numpy as np

from boundary_transfer import GRID, forecast, refine
from boundary_voc import match


class Transfer(unittest.TestCase):
    def test_refinement(self):
        for i in range(1, len(GRID) + 1):
            flags = [False] * i + [True] * (len(GRID) + 1 - i)
            mid = refine(flags, lambda t: False)
            self.assertEqual(len(mid), 12)
            self.assertLessEqual(GRID[i - 1] - mid[-1], 0.45 / 4096 + 1e-15)
        self.assertFalse(refine([False] * 7, None))
        self.assertFalse(refine([True] * 7, None))

    def test_mask_prediction(self):
        taps = [None] * 24
        for i in range(4):
            taps[4 * i] = np.array([-1, 1] * 3 + [2, 0], np.float32).reshape(
                1, 1, 1, 1, 8
            )
            taps[20 + i] = np.full((1, 1, 4, 1, 1), -8, np.float32)
        plan = forecast(taps, 6)
        self.assertEqual(plan["t"], 0.5)
        self.assertEqual(len(plan["sites"]), 4)
        self.assertAlmostEqual(plan["points"][4]["risk"], 0.1)
        self.assertEqual(plan["points"][4]["wins"], 4)
        self.assertIsNone(forecast(taps, 7)["t"])

    def test_ignore_priority_tie_and_limit(self):
        gt = [
            dict(id=i, category=1, box=[0, 0, 10, 10], difficult=int(i == 1))
            for i in (1, 2, 3)
        ]
        rows = [dict(category_id=1, location=i, bbox=[0, 0, 10, 10]) for i in range(4)]
        self.assertEqual(match(rows, gt, 0.5), ({2: 1, 3: 0}, 1))
        self.assertEqual(match(rows * 30, [], 0.5), ({}, 100))
        rows[0]["bbox"] = [0, 0, 5, 10]
        self.assertEqual(match(rows[:1], gt, 0.5), ({2: -1, 3: 0}, 0))
        self.assertEqual(match(rows[:1], gt, 0.75), ({2: -1, 3: -1}, 1))

    def test_independent_bracket_and_reversal(self):
        from boundary_replay import surfaces
        from boundary_transfer import pack

        first = dict(block=18, shape=[1, 1, 1], bits=pack(np.array([128], np.uint8)))
        plan = dict(t=0.8, sites=[[18, 0, 0, 0]], near=[[18, 0, 0, 0]], second=None)

        def measure(t, kind):
            return dict(t=t, kind=kind, first=first if t > 0.2 else None)

        origin = measure(0, "mean")
        rows = [measure(t, "fixed") for t in GRID]
        mids = refine([False] + [bool(r["first"]) for r in rows], lambda t: t > 0.2)
        rows.extend(measure(t, "mid") for t in mids)
        result = surfaces(plan, rows, origin)
        self.assertEqual(result["status"], "resolved")
        self.assertGreater(result["lower"], 0.59)
        self.assertEqual(result["unique"], 1)
        rows.extend([dict(t=0.7999, kind="low", first=None), measure(0.8001, "high")])
        self.assertEqual(surfaces(plan, rows, origin)["status"], "reversal")

    def test_risk_groups_tied_scores_before_precision(self):
        from boundary_stats import grouped_ap

        scores = np.array([1.0, 1.0, 0.0, 0.0])
        labels = np.array([True, False, True, False])
        ids = np.array([0, 1, 0, 1])
        weights = np.array([[1, 1], [1, 2], [1, 0], [0, 1]])
        values = grouped_ap(labels, scores, ids, weights)
        np.testing.assert_allclose(values, [0.5, 1 / 3, np.nan, np.nan])
