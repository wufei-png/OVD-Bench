"""CPU checks for the attention experiment. Requires the ONNX package."""

import unittest

import numpy as np

from attention import BLOCKS, inputs
from attention_boxes import match


class AttentionTests(unittest.TestCase):
    def test_interventions(self):
        text = np.ones((1, 80, 512), np.float32)
        self.assertEqual(inputs(text, "exact")["text"].shape, (1, 1, 512))
        np.testing.assert_array_equal(inputs(text, "repeat")["text"], text)
        for case, targets in (
            ("mask_18", [18]),
            ("zero", []),
            ("mask_all", BLOCKS),
            ("zero_logits", BLOCKS),
        ):
            feed = inputs(text, case)
            self.assertEqual(feed["fill"].shape, ())
            self.assertEqual(feed["fill"], 0 if case == "zero_logits" else -np.inf)
            np.testing.assert_array_equal(feed["text"][:, 0], text[:, 0])
            self.assertFalse(feed["text"][:, 1:].any())
            for i in BLOCKS:
                mask = feed[f"drop_{i}"]
                self.assertFalse(mask[0])
                self.assertEqual(mask.sum(), 79 if i in targets else 0)

    def test_match(self):
        row = np.array([[0, 0, 0.6, 10, 10, 3, 4]], np.float32)
        self.assertEqual(match(row, row[:0]), [])
        self.assertEqual(match(row[:0], row), [])
        self.assertEqual(match(row, np.repeat(row, 2, axis=0)), [1])
        other = row.copy()
        other[0, 3] += 1
        self.assertEqual(match(row, other), [0.5])
        other[0, 3] += 1
        self.assertEqual(match(row, other), [])
