"""Counterexamples to extending the certified prefix beyond its boundary."""

import unittest

import numpy as np

from expansion_prefix import replay


class Prefix(unittest.TestCase):
    def test_suppressed_deletion_and_cascade(self):
        item = dict(id="fixture", width=1280, height=1280)
        rows = np.array(
            [
                [0, 0, 0.9, 100, 100, 100, 100],
                [1, 0, 0.8, 135, 100, 100, 100],
                [2, 0, 0.7, 170, 100, 100, 100],
            ],
            np.float32,
        )
        targets = [dict(id=1, category=1, box=[120, 50, 220, 150], difficult=0)]
        suppressed = replay(rows, item, targets, {1})
        self.assertEqual(suppressed["prefix"], 2)
        self.assertEqual(suppressed["old_sequence"], suppressed["new_sequence"])
        cascade = replay(rows, item, targets, {0})
        self.assertEqual(cascade["prefix"], 0)
        self.assertEqual(cascade["released"], 1)
        self.assertEqual(cascade["blocked"], 1)
        self.assertEqual(cascade["lost_50"], 1)

    def test_match_can_switch_without_suppression(self):
        item = dict(id="fixture", width=1280, height=1280)
        rows = np.array(
            [
                [0, 0, 0.9, 100, 100, 100, 100],
                [1, 0, 0.8, 160, 100, 100, 100],
            ],
            np.float32,
        )
        targets = [dict(id=1, category=1, box=[80, 50, 180, 150], difficult=0)]
        result = replay(rows, item, targets, {0})
        self.assertEqual(result["released"], 0)
        self.assertEqual(result["blocked"], 0)
        self.assertEqual(result["lost_50"], 0)
        self.assertEqual(result["switched_50"], 1)

    def test_surviving_suffix_can_lose_original_assignment(self):
        item = dict(id="fixture", width=1280, height=1280)
        rows = np.array(
            [
                [0, 0, 0.9, 100, 100, 100, 100],
                [1, 0, 0.8, 160, 100, 100, 100],
            ],
            np.float32,
        )
        targets = [
            dict(id=1, category=1, box=[80, 50, 180, 150], difficult=0),
            dict(id=2, category=1, box=[143, 50, 243, 150], difficult=0),
        ]
        result = replay(rows, item, targets, {0})
        self.assertEqual(result["new_sequence"], "1")
        self.assertEqual(result["blocked"], 0)
        self.assertEqual(result["changes_50"], "1:0>1|2:1>-1")
