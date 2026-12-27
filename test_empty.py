"""Cross-check public v1.18 Empty traces and decoder interventions."""

import csv
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from empty_replay import FACTORS, SWAPS, decode, inverse
from empty_report import identity
from postprocess import nms

ROOT = Path(__file__).parent / "results"


def read(name, study="empty"):
    with (ROOT / study / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


class EmptyTests(unittest.TestCase):
    def test_decoder_switches(self):
        before = np.array([[5, 5, 10, 10, 0.6], [5, 5, 10, 10, 0.5]], np.float32).T
        after = np.array([[5, 5, 10, 10, 0.1], [30, 5, 10, 10, 0.7]], np.float32).T
        views = [(before, np.array([0, 0])), (after, np.array([0, 1]))]

        def swap(bits):
            return decode(views, 0.15, bits)[2]

        with patch("empty_replay.suppress", side_effect=lambda rows: (nms(rows), None)):
            self.assertEqual(swap("00000")[:, 0].tolist(), [0])
            self.assertEqual(swap("10000")[:, 0].tolist(), [1])
            self.assertEqual(swap("01000")[:, 1].tolist(), [0, 1])
            self.assertEqual(swap("00100")[:, 0].tolist(), [1])
            self.assertEqual(swap("00010")[:, 3].tolist(), [5, 5])
            self.assertEqual(swap("00001")[:, 0].tolist(), [0])
            self.assertEqual(swap("00101")[:, 3].tolist(), [30])
            self.assertEqual(swap("11111")[:, 0].tolist(), [1])
            self.assertEqual(decode(views, 0.15, "00000", True)[2].shape, (2, 7))

    def test_trajectory(self):
        tracks = read("tracks")
        self.assertEqual(len(tracks), 15585 * 2)
        self.assertEqual(len({identity(row) for row in tracks}), len(tracks))
        events = {
            identity(row): row
            for row in read("events", "invariance")
            if row["reference"] == "mask" and row["variant"] == "empty"
        }
        recoveries = {identity(row): row for row in read("recovery")}
        totals = Counter()
        for row in tracks:
            key = identity(row)
            before, after, low, variant = [
                int(row[name]) for name in ("mask", "empty", "mask_low", "empty_low")
            ]
            if before >= 0:
                self.assertEqual(before, low)
            if after >= 0:
                self.assertEqual(after, variant)
            if (before >= 0) != (after >= 0):
                event = events.pop(key)
                self.assertEqual(
                    (before, after), (int(event["before"]), int(event["after"]))
                )
            if before >= 0 > after:
                details = recoveries.pop(key)
                self.assertEqual(
                    (before, variant),
                    (int(details["original"]), int(details["recovered"])),
                )
                self.assertEqual(details["old_stage"] == "hit", before == variant)
                if variant >= 0:
                    self.assertTrue(0.001 <= float(details["new_score"]) < 0.15)
                    self.assertGreaterEqual(float(details["new_iou"]), key[-1])
                    self.assertLessEqual(int(details["new_rank"]), 100)
                    if details["old_stage"] == "nms":
                        totals[key[-1], "suppressed"] += 1
                        if details["old_parent"] == details["recovered"]:
                            totals[key[-1], "parent"] += 1
                totals[
                    key[-1],
                    "persistent"
                    if variant < 0
                    else "same"
                    if before == variant
                    else "other",
                ] += 1
            elif low >= 0 > variant:
                totals[key[-1], "new"] += 1
        self.assertFalse(events or recoveries)
        self.assertEqual(totals[0.5, "suppressed"], 3791)
        self.assertEqual(totals[0.5, "parent"], 3655)
        for iou, counts in [
            (0.5, (909, 4124, 240, 1437)),
            (0.75, (625, 2784, 893, 1030)),
        ]:
            self.assertEqual(
                tuple(
                    totals[iou, name] for name in ("same", "other", "persistent", "new")
                ),
                counts,
            )

    def test_loss_swaps(self):
        expected = {
            (identity(row), floor): row["mask_low"]
            for row in read("tracks")
            for floor, suffix in (("0.15", ""), ("0.001", "_low"))
            if int(row["mask" + suffix]) >= 0 > int(row["empty" + suffix])
        }
        groups = defaultdict(list)
        for row in read("losses"):
            self.assertEqual(
                expected.pop((identity(row), row["floor"])), row["location"]
            )
            groups[row["iou"], row["floor"]].append(row)
            self.assertEqual(
                row["stage"] == "class", row["category"] != row["empty_label"]
            )
            if row["stage"] == "nms":
                self.assertGreaterEqual(
                    float(row["parent_score"]), float(row["empty_score"])
                )
                self.assertGreater(float(row["parent_iou"]), 0.45 - 1e-6)
        self.assertFalse(expected)
        for summary in read("swaps"):
            if summary["cohort"] != "all":
                continue
            rows = groups.pop((summary["iou"], summary["floor"]))
            self.assertEqual(len(rows), int(summary["losses"]))
            for field, code in zip(FACTORS, SWAPS, strict=True):
                self.assertEqual(
                    sum(int(row["loc_" + code]) < 0 for row in rows),
                    int(summary["lose_" + field]),
                )
                self.assertEqual(
                    sum(int(row["loc_" + inverse(code)]) >= 0 for row in rows),
                    int(summary["restore_" + field]),
                )
            self.assertEqual(
                sum(int(row["loc_bypass"]) >= 0 for row in rows),
                int(summary["restore_bypass"]),
            )
        self.assertFalse(groups)

    def test_block_exposure(self):
        by_name = defaultdict(list)
        for row in read("exposure"):
            by_name[row["name"]].append(row)
            self.assertLessEqual(int(row["lost"]), int(row["tp"]))
            self.assertLessEqual(int(row["tp"]), int(row["eligible"]))
            self.assertEqual(not row["risk"], int(row["tp"]) == 0)
        zero, empty = by_name["zero"], by_name["empty"]
        for field in ("image", "tp", "eligible"):
            self.assertEqual(
                [row[field] for row in zero], [row[field] for row in empty]
            )
        for field in ("wins", "peak_margin"):
            self.assertLess(
                max(float(row[field]) for row in zero),
                min(float(row[field]) for row in empty),
            )
        self.assertEqual(len(empty), 64)
        self.assertEqual(sum(int(row["lost"]) for row in empty), 40)
        strata = Counter((row["eligible"], row["tp"]) for row in empty if row["risk"])
        for row in read("risk"):
            self.assertEqual(
                int(row["matched_images"]),
                sum(size for size in strata.values() if size > 1),
            )

    def test_width_and_predecessors(self):
        rows = read("width")
        self.assertEqual(
            [(row["category"], row["parent"]) for row in rows],
            [("1", "32499"), ("47", "32457")],
        )
        for row in rows:
            self.assertEqual((row["image"], row["location"]), ("456559", "32385"))
            self.assertTrue(0.001 <= float(row["score"]) < 0.15)
            self.assertGreater(float(row["parent_iou"]), 0.45)
        timing = {
            (row["name"], row["predecessor"]): int(row["images"])
            for row in read("timing")
        }
        self.assertEqual(timing["mask", "first"], 834)
        self.assertEqual(timing["mask", "exact"], 4166)
        self.assertEqual(sum(timing.values()), 30000)
