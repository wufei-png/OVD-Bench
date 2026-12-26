"""Rejoin the public v1.18 block responses and prospective tables."""

import csv
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).parent / "results"
BLOCKS = {12: 8, 15: 4, 18: 2, 21: 1}


def read(name):
    with (ROOT / "invariance" / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def key(row):
    return row["image"], row["annotation"], row["iou"]


class Invariance(unittest.TestCase):
    def test_archive_bridge(self):
        with (ROOT / "paired/traces.csv").open() as source:
            expected = {
                key(row): (row["transition"], int(row["location"]))
                for row in csv.DictReader(source)
                if row["reference"] == "A1-world-ort32-mask"
                and row["variant"] == "A1-world-ort32-zero_control"
                and row["cutoff"] == "0.15"
                and row["iou"] in ("0.5", "0.75")
            }
        actual = {}
        for row in read("objects"):
            before, after = int(row["loc_0000"]), int(row["loc_1111"])
            if (before >= 0) != (after >= 0):
                actual[key(row)] = (
                    "gain" if after >= 0 else "loss",
                    max(before, after),
                )
        self.assertEqual(actual, expected)
        bridge = read("bridge")
        self.assertEqual(len(bridge), 196 * 4)
        self.assertEqual(len({(row["image"], row["subset"]) for row in bridge}), 392)
        self.assertEqual(
            len({(row["image"], row["subset"], row["sha"]) for row in bridge}), 392
        )
        self.assertEqual(
            len({(row["image"], row["base"], row["block"]) for row in read("local")}),
            6272,
        )
        self.assertEqual(len(read("inherited")), 1176)

    def test_factorial_response(self):
        edges = {}
        faces = {}
        for row in read("objects"):
            target = key(row)
            found = [int(row[f"loc_{index:04b}"]) >= 0 for index in range(16)]
            changed = [index for index, hit in enumerate(found) if hit != found[0]]
            minimal = [
                index
                for index in changed
                if all(index & other != other for other in changed if other != index)
            ]
            self.assertEqual(
                minimal, [int(value, 2) for value in row["minimal"].split()]
            )
            reversals = interactions = 0
            for base in range(16):
                free = [number for number, bit in BLOCKS.items() if not base & bit]
                for number in free:
                    sign = found[base | BLOCKS[number]] - found[base]
                    if sign:
                        reversal = int(base in changed)
                        reversals += reversal
                        edges[target, base, number] = sign, reversal
                for first, second in combinations(free, 2):
                    left, right = base | BLOCKS[first], base | BLOCKS[second]
                    contrast = (
                        found[left | right] + found[base] - found[left] - found[right]
                    )
                    if contrast:
                        interactions += 1
                        faces[target, base, first, second] = contrast
            self.assertEqual(
                (reversals, interactions),
                (int(row["reversals"]), int(row["interactions"])),
            )
        for row in read("edges"):
            self.assertEqual(
                edges.pop((key(row), int(row["base"], 2), int(row["block"]))),
                (int(row["sign"]), int(row["reversal"])),
            )
            self.assertEqual(
                int(row["sign"]), (row["stage1"] == "hit") - (row["stage0"] == "hit")
            )
        for row in read("faces"):
            self.assertEqual(
                faces.pop(
                    (
                        key(row),
                        int(row["base"], 2),
                        int(row["first"]),
                        int(row["second"]),
                    )
                ),
                int(row["delta"]),
            )
        self.assertFalse(edges or faces)

    def test_vocabulary(self):
        eligible = {1: 10777, 62: 1771, 84: 1129, 44: 1013, 47: 895}
        events = Counter()
        for row in read("events"):
            for category in ("0", row["category"]):
                events[
                    row["reference"],
                    row["variant"],
                    category,
                    row["iou"],
                    row["transition"],
                ] += 1
        counts = read("counts")
        comparisons = read("disagreements")
        self.assertEqual((len(counts), len(comparisons)), (144, 12))
        for row in counts:
            total = eligible.get(int(row["category"]), sum(eligible.values()))
            self.assertEqual(total, int(row["eligible"]))
            self.assertEqual(
                total,
                sum(int(row[name]) for name in ("both", "neither", "lost", "gained")),
            )
            for transition in ("lost", "gained"):
                self.assertEqual(
                    int(row[transition]),
                    events.pop(
                        (
                            row["reference"],
                            row["variant"],
                            row["category"],
                            row["iou"],
                            transition,
                        ),
                        0,
                    ),
                )
            self.assertEqual(int(row["fp1"]) - int(row["fp0"]), int(row["delta_fp"]))
        self.assertFalse(events)
        for row in comparisons:
            self.assertEqual(int(row["images"]), 5000)
            if int(row["failed_byte_identical"]) == 0:
                for field in (
                    "failed_within_tolerance",
                    "failed_decisions_identical",
                    "changed",
                    "flips",
                ):
                    self.assertEqual(int(row[field]), 0)
                paired = [
                    entry
                    for entry in counts
                    if entry["reference"] == row["reference"]
                    and entry["variant"] == row["variant"]
                ]
                self.assertEqual(len(paired), 12)
                self.assertTrue(
                    all(
                        entry["gt_identical"] == "True" and entry["delta_fp"] == "0"
                        for entry in paired
                    )
                )
        self.assertEqual(len(read("probes")), 64 * 5 * 4)
        self.assertEqual(len(read("ap")), 6 * 4)

    def test_decoder_swaps(self):
        expected = {
            (key(row), row["base"], row["block"]): int(row["sign"])
            for row in read("edges")
        }
        for row in read("decoder"):
            sign = expected.pop((key(row), row["base"], row["block"]))
            self.assertEqual(int(row["hit_1111"]) - int(row["hit_0000"]), sign)
            self.assertEqual(
                int(row["score_sufficient"]), row["hit_1100"] == row["hit_1111"]
            )
            self.assertEqual(
                int(row["box_sufficient"]), row["hit_0011"] == row["hit_1111"]
            )
        self.assertFalse(expected)

    def test_zero_fill_replay(self):
        expected = {
            key(row): row
            for row in read("events")
            if row["reference"] == "mask" and row["variant"] == "zero"
        }
        for row in read("zero"):
            event = expected.pop(key(row))
            self.assertEqual(event, {field: row[field] for field in event})
            for case, side in (("mask", "before"), ("zero", "after")):
                stage = row[case + "_stage"]
                self.assertEqual(stage == "hit", int(row[side]) >= 0)
                self.assertEqual(row[case + "_label"], row["category"])
                if stage == "hit":
                    self.assertEqual(row[case + "_assigned"], row["annotation"])
                elif stage == "cutoff":
                    self.assertLess(float(row[case + "_score"]), 0.15)
                elif stage == "nms":
                    self.assertTrue(row[case + "_suppressor"])
                else:
                    self.assertEqual(stage, "localization")
                    self.assertLess(float(row[case + "_iou"]), float(row["iou"]))
        self.assertFalse(expected)

    def test_width_boundary_and_dense_agreement(self):
        width = read("width")
        self.assertEqual(len(width), 128)
        self.assertEqual(len({row["image"] for row in width}), 125)
        self.assertEqual(sum(row["within_tolerance"] == "True" for row in width), 6)
        for row in width:
            self.assertNotEqual(row["mask_id"], row["exact_id"])
            self.assertLess(
                max(float(row["mask_score"]), float(row["exact_score"])), 0.15
            )
        for row in read("disagreements"):
            if row["reference"] == "mask":
                if row["variant"] in ("repeat", "mean"):
                    self.assertEqual(int(row["failed_byte_identical"]), 0)
                if row["variant"] == "exact":
                    self.assertEqual(int(row["flips"]), len(width))
                    self.assertEqual(int(row["failed_survivors_identical"]), 0)
        for row in read("probes"):
            if row["name"] in ("repeat", "mean"):
                self.assertEqual(int(row["wins"]), 0)
                self.assertLessEqual(float(row["peak_margin"]), 0)
                for field in (
                    "active_delta",
                    "maximum_delta",
                    "gate_delta",
                    "feature_delta",
                ):
                    self.assertEqual(float(row[field]), 0)
        ap = {row["name"]: row for row in read("ap") if row["cutoff"] == "0.15"}
        self.assertEqual(len(read("audit")), 6)
        for row in read("audit"):
            for field in ("ap", "ap50", "ap75", "ar100"):
                self.assertAlmostEqual(
                    float(row[field]), float(ap[row["name"]][field]), delta=1e-6
                )
