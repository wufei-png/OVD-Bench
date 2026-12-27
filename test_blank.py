"""CPU checks for the approved two-factor Empty intervention."""

import unittest
from collections import Counter
from itertools import permutations, product

import numpy as np

from blank_report import outcome, prediction
from blank_run import ARMS, BLOCKS, ENDS, feeds, order


class BlankTests(unittest.TestCase):
    def test_balanced_four_masks(self):
        orders = [order(index) for index in range(64)]
        for position in range(4):
            self.assertEqual(
                Counter(row[position] for row in orders), dict.fromkeys(ARMS, 16)
            )
        edges = Counter(pair for row in orders for pair in zip(row, row[1:]))
        self.assertEqual(edges, dict.fromkeys(permutations(ARMS, 2), 16))
        text = np.zeros((1, 80, 512), np.float32)
        text[:, 5:] = 1
        shared, independent = feeds(text)
        for arm, feed in independent.items():
            self.assertIs(feed["text"], text)
            for block, bit in zip(BLOCKS, arm, strict=True):
                keep = feed[f"keep_{block}"]
                np.testing.assert_array_equal(
                    keep.ravel(), np.arange(80) < (5 if bit == "0" else 80)
                )
                if arm in ENDS:
                    np.testing.assert_array_equal(keep, shared[arm]["keep"])

    def test_sufficiency_and_rescue(self):
        for first, rest in product((0, 1), repeat=2):
            locations = dict(zip(ARMS, (0, first - 1, rest - 1, -1), strict=True))
            row = outcome(locations)
            self.assertEqual(row["cell"], f"{first}{rest}")
            self.assertEqual(row["sufficient"], 1 - first)
            self.assertEqual(row["rescued"], rest)
            self.assertEqual(row["interaction"], 1 - first - rest)
            locations["1111"] = 42
            self.assertIsNone(outcome(locations)["cell"])

    def test_same_location_is_not_same_prediction(self):
        original = np.array([10, 10, 20, 20, 0.7, 0.4, 0.1, 0.1, 0.1], np.float32)
        for index in range(9):
            modified = original.copy()
            modified[index] = np.nextafter(modified[index], np.float32(0))
            result = prediction(original, modified)
            self.assertEqual(result["same_prediction"], index > 4)
            self.assertFalse(result["same_active"])
        self.assertTrue(prediction(original, original)["same_active"])
