"""CPU checks for the approved two-factor Empty intervention."""

import json
import unittest
from collections import Counter
from itertools import permutations, product
from pathlib import Path

import numpy as np

from blank_report import FIELDS, outcome, prediction, rows
from blank_rules import FLOOR, loss_cells, segments, signed
from blank_run import ARMS, BLOCKS, ENDS, feeds, order
from empty_report import identity
from padding_study import CHANNEL_IDS

RESULTS = Path(__file__).parent / "results"
BLANK = RESULTS / "blank"


class BlankTests(unittest.TestCase):
    def test_exact_cutoff_partitions(self):
        middle = float(np.float32(0.15))
        values = (-1.0, FLOOR, middle, 1.0)
        for scores in product(values, repeat=4):
            parts = list(segments(*scores))
            for cutoff in (FLOOR, 0.05, middle, 0.5, 1.0):
                actual = [
                    cell
                    for low, high, closed, cell in parts
                    if (low < cutoff or (closed and low == cutoff)) and cutoff <= high
                ]
                cells = loss_cells(np.array(scores), cutoff)
                self.assertEqual(
                    actual, [key for key, present in cells.items() if present]
                )
        self.assertEqual(signed([False, True, True, False]), -2)
        self.assertEqual(signed([True, False, False, True]), 2)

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


class BlankResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = [row["image"] for row in rows(RESULTS / "paired/images.csv")[:64]]
        cls.objects = {
            (identity(row), row["floor"]): row for row in rows(BLANK / "objects.csv")
        }
        cls.candidates = {
            (identity(row), row["floor"], row["location"], row["arm"]): row
            for row in rows(BLANK / "candidates.csv")
        }

    def test_bridge_and_outcomes(self):
        bridge = rows(BLANK / "bridge.csv")
        self.assertEqual(
            [(row["image"], row["arm"]) for row in bridge],
            list(product(self.images, ARMS)),
        )
        for row in bridge:
            self.assertEqual(row["full"], row["probe"])
            if row["arm"] in ENDS:
                self.assertEqual(row["full"], row["shared"])
                self.assertEqual(
                    row["archive"], row["active" if row["arm"] == "0000" else "full"]
                )
        historical = {
            identity(row): row
            for row in rows(RESULTS / "empty/tracks.csv")
            if row["image"] in self.images
        }
        self.assertEqual(len(historical), 113 * 2)
        self.assertEqual(set(self.objects), set(product(historical, ("0.15", "0.001"))))
        cells = Counter()
        for (key, floor), row in self.objects.items():
            suffix = "" if floor == "0.15" else "_low"
            self.assertEqual(row["loc_0000"], historical[key]["mask" + suffix])
            self.assertEqual(row["loc_1111"], historical[key]["empty" + suffix])
            hits = [int(int(row["loc_" + arm]) >= 0) for arm in ARMS]
            self.assertEqual(hits, [int(row["hit_" + arm]) for arm in ARMS])
            before, first, rest, after = hits
            self.assertEqual(int(row["interaction"]), after - first - rest + before)
            self.assertEqual((first, rest), (after, before))
            if before > after:
                self.assertEqual(row["cell"], f"{first}{rest}")
                self.assertEqual(
                    (row["sufficient"], row["rescued"]), (str(1 - first), str(rest))
                )
                cells[f"{key[-1]}/{floor}"] += 1
            else:
                self.assertFalse(row["cell"] or row["sufficient"] or row["rescued"])
        evidence = json.loads((BLANK / "evidence.json").read_text())
        self.assertEqual(
            evidence["cells"], {key: {"01": value} for key, value in cells.items()}
        )
        for row in rows(BLANK / "metrics.csv"):
            selected = [
                obj
                for obj in self.objects.values()
                if obj["floor"] == row["floor"] and obj["iou"] == row["iou"]
            ]
            self.assertEqual(len(selected), int(row["eligible"]))
            self.assertEqual(
                sum(int(obj["hit_" + row["arm"]]) for obj in selected), int(row["hits"])
            )

    def test_candidate_vectors_and_contrasts(self):
        vectors = {}
        for key, row in self.candidates.items():
            target, floor, location, arm = key
            vector = np.array([row[field] for field in FIELDS], np.float32)
            vectors[key] = vector.astype(np.float64)
            self.assertEqual(int(row["winner"]), CHANNEL_IDS[vector[4:].argmax()])
            self.assertEqual(np.float32(row["score"]), vector[4:].max())
            self.assertEqual(
                np.float32(row["target_score"]),
                vector[4 + CHANNEL_IDS.index(target[1])],
            )
            self.assertEqual(bool(row["rank"]), vector[4:].max() >= np.float32(floor))
            self.assertEqual(
                bool(int(row["matched"])),
                self.objects[target, floor]["loc_" + arm] == location,
            )
            if row["parent"]:
                self.assertGreater(float(row["parent_iou"]), 0.45)
                self.assertGreaterEqual(float(row["parent_score"]), float(row["score"]))
                self.assertFalse(row["kept_rank"])
        for row in rows(BLANK / "contrasts.csv"):
            key = (identity(row), row["floor"], row["location"])
            before, first, rest, after = (vectors.pop((*key, arm)) for arm in ARMS)
            np.testing.assert_array_equal(
                after - first - rest + before, [float(row[field]) for field in FIELDS]
            )
        self.assertFalse(vectors)

    def test_replacement_routes(self):
        high = {
            key: row
            for (key, floor), row in self.objects.items()
            if key[-1] == 0.5 and floor == "0.15" and row["cell"]
        }
        self.assertEqual(len(high), 40)
        exact = 0
        for key, row in high.items():
            self.assertEqual(row["loc_0111"], row["loc_0000"])
            location = (key, "0.15", row["loc_0000"])
            before, rescued = (
                self.candidates[(*location, arm)] for arm in ("0000", "0111")
            )
            same = all(before[field] == rescued[field] for field in FIELDS)
            self.assertEqual(int(rescued["same_active"]), same)
            self.assertEqual(int(rescued["same_prediction"]), same)
            exact += same
        self.assertEqual(exact, 4)
        history = {
            identity(row): row
            for row in rows(RESULTS / "empty/recovery.csv")
            if identity(row) in high and row["recovered"] not in ("-1", row["original"])
        }
        self.assertEqual(len(history), 35)
        routes = Counter()
        for row in rows(BLANK / "pairs.csv"):
            key, arm = identity(row), row["arm"]
            if key not in history or row["floor"] != "0.001":
                continue
            original, replacement = row["original"], row["replacement"]
            self.assertEqual(
                (original, replacement),
                (history[key]["original"], history[key]["recovered"]),
            )
            old, new = (
                self.candidates[key, "0.001", loc, arm]
                for loc in (original, replacement)
            )
            self.assertEqual((old["winner"], new["winner"]), (row["category"],) * 2)
            self.assertEqual(
                float(row["gap"]),
                float(np.float32(new["score"])) - float(np.float32(old["score"])),
            )
            self.assertEqual(row["gap"], row["target_gap"])
            matched = self.objects[key, "0.001"]["loc_" + arm]
            self.assertEqual(row["matched"], matched)
            takeover = matched == replacement and old["parent"] == replacement
            reverse = matched == original and new["parent"] == original
            self.assertEqual(
                (int(row["takeover"]), int(row["reverse"])), (takeover, reverse)
            )
            if arm == "1111":
                self.assertEqual(old["parent"], history[key]["old_parent"])
            if takeover or reverse:
                self.assertGreater(float(row["mutual_iou"]), 0.45)
                self.assertEqual(int(old["rank"]) > int(new["rank"]), takeover)
            routes[arm, "original"] += matched == original
            routes[arm, "replacement"] += matched == replacement
            routes[arm, "takeover"] += takeover
            routes[arm, "reverse"] += reverse
        self.assertEqual(
            [
                tuple(
                    routes[arm, name]
                    for name in ("original", "replacement", "takeover", "reverse")
                )
                for arm in ARMS
            ],
            [(35, 0, 0, 32), (1, 34, 33, 1), (35, 0, 0, 32), (0, 35, 34, 0)],
        )
