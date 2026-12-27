"""CPU fixtures for v1.18. No checkpoint, images or CUDA required."""

import csv
import hashlib
import unittest
from contextlib import redirect_stdout

import numpy as np
from pycocotools.coco import COCO

from mask_export import SUBSETS
from padding_study import (
    CHANNEL_IDS,
    attribution,
    compare_active,
    diagnostic_images,
    hull_check,
    inherited_effect,
    local_effect,
    score_vocabulary,
    vocabulary_inputs,
)
from paired import ROOT
from tools.invariance_report import public_identity


class PaddingTests(unittest.TestCase):
    def test_public_identity(self):
        import json

        public = json.loads((ROOT / "results/invariance/identity.json").read_text())
        private = dict(public, device="Tesla T4, GPU-abcd, 570.133.07", host="private")
        self.assertEqual(public_identity(private), public)
        self.assertIn("GPU-abcd", private["device"])
        with self.assertRaises(ValueError):
            public_identity(dict(private, device="unrecognized"))
        with self.assertRaises(ValueError):
            public_identity(dict(private, sources={"extra": "GPU-abcd"}))

    def test_assignment(self):
        with (ROOT / "results/paired/images.csv").open() as source:
            images = [dict(id=int(row["image"])) for row in csv.DictReader(source)]
        selected = diagnostic_images(images)
        self.assertEqual(selected[:64], images[:64])
        payload = "".join(f"{item['id']}\n" for item in selected).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "0b667bb614ca1114532e5d8cd0eb842756441fa96c07fc0838e34a0242987dbf",
        )

    def test_edges_and_interactions(self):
        hits = {key: key[:2] == "11" and key[3] == "0" for key in SUBSETS}
        result = attribution(hits)
        self.assertEqual(len(result["edges"]), 32)
        self.assertEqual(result["minimal"], ["1100"])
        self.assertEqual(result["reversals"], [("1100", 21), ("1110", 21)])
        self.assertEqual(result["interactions"]["0000", 12, 15], 1)
        self.assertNotIn(("0001", 12, 15), result["interactions"])
        loss = attribution({key: key[2] == "0" for key in SUBSETS})
        self.assertEqual(loss["minimal"], ["0010"])
        self.assertEqual(loss["edges"]["0000", 18], -1)
        self.assertFalse(loss["interactions"])
        del hits["0010"]
        with self.assertRaises(ValueError):
            attribution(hits)

    def test_local_win_and_inherited_change(self):
        logits = np.zeros((3, 80), np.float32)
        logits[:, 0] = [-1, 0, 1]
        gate = np.array([0.25, 0.5, 0.75], np.float32)
        off = logits, logits[:, 0], gate, gate
        new = np.array([0.5, 0.5, 0.75], np.float32)
        on = logits, logits.max(-1), new, new
        effect = local_effect(off, on, 1)
        self.assertEqual(
            (effect["wins"], effect["ties"], effect["gate_delta"]), (1, 1, 0.25)
        )
        with self.assertRaisesRegex(ValueError, "Pre-mask"):
            local_effect(off, (logits + 1, *on[1:]), 1)
        with self.assertRaisesRegex(ValueError, "without local win"):
            local_effect(off, (logits, on[1], new + 1, new), 1)
        upstream = logits.copy()
        upstream[:, 0] += 1
        downstream = upstream, upstream[:, 0], gate + 0.125, gate + 0.125
        inherited = inherited_effect(off, downstream, 1)
        self.assertEqual((inherited["eligible"], inherited["changed"]), (2, 2))
        with self.assertRaisesRegex(ValueError, "masked block"):
            inherited_effect(on, downstream, 1)

    def test_affine_hull_and_normalization_counterexample(self):
        active = np.eye(2, dtype=np.float32)
        mean = active.mean(0)
        rows = np.vstack((active, active[0], mean, mean / np.linalg.norm(mean)))
        logits = np.ones((1, 2), np.float32) @ rows.T + 2
        self.assertEqual(hull_check(logits[:, :4], 2)["wins"], 0)
        self.assertFalse(hull_check(logits, 2)["within_tolerance"])
        rounded = hull_check(np.array([[1, 1 + 1e-6]], np.float32), 1)
        self.assertEqual(rounded["wins"], 1)
        self.assertTrue(rounded["within_tolerance"])

    def test_fills_and_blank_aliases(self):
        active = np.eye(5, 512, dtype=np.float32)[None]
        blanks = np.ones((2, 512), np.float32)
        feeds = dict(vocabulary_inputs(active, blanks))
        self.assertEqual(
            list(feeds), ["mask", "zero", "repeat", "mean", "empty", "exact"]
        )
        for name, feed in feeds.items():
            self.assertEqual(feed["text"][:, :5].tobytes(), active.tobytes())
            if name != "exact":
                self.assertEqual(feed["keep"].sum(), 5 if name == "mask" else 80)
        self.assertEqual(feeds["exact"]["text"].shape, active.shape)
        self.assertNotIn("keep", feeds["exact"])
        np.testing.assert_array_equal(feeds["mask"]["text"], feeds["zero"]["text"])
        np.testing.assert_array_equal(feeds["zero"]["text"][:, 5:], 0)
        np.testing.assert_array_equal(
            feeds["repeat"]["text"][:, 5:], active[:, :1].repeat(75, 1)
        )
        np.testing.assert_array_equal(
            feeds["mean"]["text"][:, 5:], active.mean(1, keepdims=True).repeat(75, 1)
        )
        blanks[1, 0] = 0
        self.assertIn("space", dict(vocabulary_inputs(active, blanks)))

    def test_strict_and_numeric_failure(self):
        raw = np.zeros((84, 4), np.float32)
        raw[4] = 0.5
        changed = raw.copy()
        changed[9] = 1
        self.assertIsNone(compare_active(raw, changed)["first"])
        changed[8, 2] = 1e-7
        changed[2, 3] = 1e-4
        result = compare_active(raw, changed[:9])
        self.assertEqual(result["first"], (2, 8))
        self.assertFalse(result["byte_identical"])
        self.assertTrue(result["decisions_identical"])
        self.assertTrue(result["within_tolerance"])
        changed[8, 2] = 1e-4
        self.assertFalse(compare_active(raw, changed)["within_tolerance"])
        changed[8, 2] = np.nan
        with self.assertRaises(ValueError):
            compare_active(raw, changed)

    def test_flip_within_tolerance(self):
        before = np.zeros((9, 3), np.float32)
        before[4, 1] = before[8, 1] = 0.5
        after = before.copy()
        after[8, 1] = np.nextafter(np.float32(0.5), np.float32(1))
        result = compare_active(before, after)
        self.assertFalse(result["byte_identical"])
        self.assertTrue(result["within_tolerance"])
        self.assertFalse(result["decisions_identical"])
        self.assertEqual(result["flips"], 1)

    def test_cutoff_and_rank_without_class_change(self):
        before = np.zeros((9, 2), np.float32)
        before[4] = 0.15
        for direction in (0, 1):
            after = before.copy()
            after[4, 1] = np.nextafter(before[4, 1], np.float32(direction))
            result = compare_active(before, after)
            self.assertEqual(result["flips"], 0)
            self.assertTrue(result["within_tolerance"])
            self.assertFalse(result["decisions_identical"])
            self.assertEqual(result["candidates_identical"], bool(direction))
            self.assertFalse(result["ranking_identical"])

    def test_sparse_categories_under_permutation(self):
        images = [dict(id=number, width=1280, height=1280) for number in range(1, 5)]
        truth = COCO()
        truth.dataset = dict(
            info={},
            images=images,
            categories=[dict(id=number) for number in CHANNEL_IDS],
            annotations=[
                dict(
                    id=1,
                    image_id=1,
                    category_id=84,
                    bbox=[5, 5, 10, 10],
                    area=100,
                    iscrowd=0,
                )
            ],
        )
        self.assertEqual(CHANNEL_IDS, (1, 62, 84, 44, 47))
        with redirect_stdout(None):
            truth.createIndex()
            for channels in (CHANNEL_IDS, (84, 47, 1, 44, 62)):
                rows = np.array(
                    [[37, channels.index(84), 0.9, 10, 10, 10, 10]], np.float32
                )
                detections = [(1, rows)] + [
                    (item["id"], rows[:0]) for item in images[1:]
                ]
                pool, metrics = score_vocabulary(truth, images, detections, channels)
                self.assertEqual(pool.ledger, {(1, 84, 1): [37, 37]})
                self.assertAlmostEqual(metrics["ap"], 100)
                with self.assertRaises(ValueError):
                    score_vocabulary(truth, images, detections[:-1], channels)
                rows[0, 1] = -1
                with self.assertRaises(ValueError):
                    score_vocabulary(truth, images, detections, channels)
