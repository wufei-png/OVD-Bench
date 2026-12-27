"""Cross-check published R4936 transitions, threshold widths and D64 reuse."""

import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from blank_report import rows
from blank_run import ARMS, read
from empty_report import identity

RESULTS = Path(__file__).parent / "results"
FULL = RESULTS / "blank-full"


def scores(row):
    return tuple(float(np.float32(row["score_" + arm])) for arm in ARMS)


def hits(row, cutoff):
    return "".join(str(int(value >= np.float32(cutoff))) for value in scores(row))


class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = rows(FULL / "breakpoints.csv")
        cls.pilot = {
            int(row["image"]) for row in rows(RESULTS / "paired/images.csv")[:64]
        }

    def test_endpoint_reuse(self):
        self.assertEqual(
            read(FULL / "evidence.json")["pilot"],
            read(RESULTS / "blank/evidence.json")["seal"],
        )
        archive = {identity(row): row for row in rows(RESULTS / "empty/tracks.csv")}
        pilot = {
            (identity(row), row["floor"]): row
            for row in rows(RESULTS / "blank/objects.csv")
        }
        for row in self.records:
            key = identity(row)
            endpoints = archive.pop(key)
            for cutoff, suffix in (("0.001", "_low"), ("0.15", "")):
                found = hits(row, cutoff)
                locations = [
                    row["loc_" + arm] if hit == "1" else "-1"
                    for arm, hit in zip(ARMS, found, strict=True)
                ]
                self.assertEqual(
                    (locations[0], locations[-1]),
                    (endpoints["mask" + suffix], endpoints["empty" + suffix]),
                )
                if key[0] in self.pilot:
                    original = pilot.pop((key, cutoff))
                    self.assertEqual(
                        locations, [original["loc_" + arm] for arm in ARMS]
                    )
        self.assertFalse(archive or pilot)

    def test_cells_and_recovery(self):
        counts = defaultdict(Counter)
        for row in self.records:
            image, category, _, iou = identity(row)
            for cutoff in ("0.15", "0.001"):
                found = hits(row, cutoff)
                if found[0] + found[3] != "10":
                    continue
                quality = int(row["exact_0000_0111"])
                same = found[2] == "1" and row["loc_0000"] == row["loc_0111"]
                groups = ["all"]
                if cutoff == "0.001":
                    groups.append(
                        "persistent" if hits(row, "0.15")[0] == "1" else "new"
                    )
                for cohort in ("All", "D64" if image in self.pilot else "R4936"):
                    for label in (0, category):
                        for group in groups:
                            bucket = counts[cohort, label, iou, cutoff, group]
                            bucket["lost"] += 1
                            bucket["cell_" + found[1:3]] += 1
                            bucket["original"] += same
                            bucket["prediction"] += same and quality >= 1
                            bucket["active"] += same and quality == 2
        for row in rows(FULL / "losses.csv"):
            bucket = counts.pop(
                (
                    row["cohort"],
                    int(row["category"]),
                    float(row["iou"]),
                    row["floor"],
                    row["group"],
                ),
                Counter(),
            )
            for key in (
                "lost",
                "cell_00",
                "cell_01",
                "cell_10",
                "cell_11",
                "original",
                "prediction",
                "active",
            ):
                self.assertEqual(int(row[key]), bucket[key])
            self.assertEqual(int(row["exception"]), bucket["lost"] - bucket["cell_01"])
            self.assertEqual(int(row["rescued"]), bucket["cell_01"] + bucket["cell_11"])
            self.assertEqual(
                int(row["sufficient"]), bucket["cell_01"] + bucket["cell_00"]
            )
        self.assertFalse(counts)

    def test_widths_and_downstream_audit(self):
        floor = float(np.float32(0.001))
        widths = Counter()
        expected = set()
        for row in self.records:
            before, first, rest, after = scores(row)
            iou = row["iou"]
            widths[iou, "total"] += max(0, before - max(after, floor))
            widths[iou, "any"] += max(0, before - max(after, floor))
            widths[iou, "exception"] += max(0, before - max(after, floor)) - max(
                0, min(before, rest) - max(after, first, floor)
            )
            widths[iou, "masked"] += max(0, before - max(rest, floor))
            widths[iou, "admitted"] += max(0, first - max(after, floor))
            for cutoff in ("0.15", "0.001"):
                found = hits(row, cutoff)
                for index in (0, 1):
                    if found[index] == "1" and found[index + 2] == "0":
                        expected.add((identity(row), cutoff, ARMS[index]))
        totals = Counter()
        for row in rows(FULL / "widths.csv"):
            if row["cohort"] == "All" and row["category"] == "0":
                key = "total" if row["event"].isdigit() else row["event"]
                totals[row["iou"], key] += float(row["width"])
        for key, value in widths.items():
            self.assertAlmostEqual(totals[key], value, places=9)
        cases = {}
        for row in rows(FULL / "exceptions.csv"):
            if row["exploratory"] == "1":
                cases[row["annotation"]] = row["floor"], row["hits"]
            else:
                expected.remove((identity(row), row["floor"], row["left"]))
        self.assertFalse(expected)
        self.assertEqual(
            cases, {"546837": ("0.5", "1000"), "487901": ("0.1155", "1110")}
        )

    def test_paired_support(self):
        metrics = {
            (row["cohort"], row["floor"], row["arm"]): float(row["ap"])
            for row in rows(FULL / "metrics.csv")
        }
        for row in rows(FULL / "ap.csv"):
            before, first, rest, after = values = [
                metrics[row["cohort"], row["floor"], arm] for arm in ARMS
            ]
            if row["edge"] == "interaction":
                delta = after - first - rest + before
            else:
                left, right = row["edge"].split("_")
                delta = values[ARMS.index(right)] - values[ARMS.index(left)]
            self.assertAlmostEqual(float(row["delta_ap"]), delta, places=6)
            self.assertEqual(int(row["delta_ap_valid"]), 400)
        for row in rows(FULL / "edges.csv"):
            self.assertEqual(int(row["source"]), int(row["both"]) + int(row["lost"]))
            self.assertEqual(int(row["target"]), int(row["both"]) + int(row["gained"]))
            self.assertEqual(float(row["delta_fp"]), int(row["fp1"]) - int(row["fp0"]))
            self.assertEqual(int(row["delta_fp_valid"]), 2000)
