"""Recheck the public v1.16 evidence without the original GPU or archives."""

import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def rows(name):
    path = Path(__file__).parent / "results" / "paired" / (name + ".csv")
    with path.open() as source:
        yield from csv.DictReader(source)


class PairedResults(unittest.TestCase):
    def test_transitions(self):
        fields = ("reference", "variant", "cutoff", "iou")
        events = Counter()
        for row in rows("traces"):
            key = tuple(row[field] for field in fields)
            events[key, row["transition"]] += 1
            self.assertNotEqual(row["stage"], "unresolved")
        cells = list(rows("counts"))
        self.assertEqual(len(cells), 454)
        for row in cells:
            total = int(row["N"])
            self.assertEqual(sum(int(row[field]) for field in "CLGM"), total)
            self.assertEqual(int(row["fp1"]) - int(row["fp0"]), int(row["delta_fp"]))
            for field, direction in (("L", "loss"), ("G", "gain")):
                self.assertAlmostEqual(int(row[field]) / total, float(row[direction]))
                if row["category"] == "0":
                    key = tuple(row[name] for name in fields)
                    self.assertEqual(events.pop((key, direction), 0), int(row[field]))
        self.assertFalse(events)
        primary = list(rows("primary_events"))
        self.assertEqual(
            Counter(row["transition"] for row in primary), dict(loss=51, gain=45)
        )
        self.assertEqual(len({row["image"] for row in primary}), 89)

    def test_batch_records(self):
        ids = [int(row["image"]) for row in rows("images")]
        calls = defaultdict(list)
        for row in rows("calls"):
            size = int(row["batch"])
            self.assertLessEqual(int(row["ordered"]), int(row["nms_end"]))
            self.assertEqual(len(json.loads(row["ids"])), size)
            calls[row["model"], size].append(row)
        self.assertEqual(len(calls), 6)
        for budget in rows("budgets"):
            model, size = budget["model"], int(budget["batch"])
            sample = calls.pop((model, size))
            for repeat in range(3):
                members = [
                    image
                    for row in sample
                    if int(row["round"]) == repeat
                    for image in json.loads(row["ids"])
                ]
                self.assertEqual(members, ids)
            times = np.array([int(row["nms_end"]) for row in sample]) / 1e6
            self.assertAlmostEqual(15000000 / times.sum(), float(budget["ips"]))
            self.assertAlmostEqual(np.percentile(times, 95), float(budget["p95_ms"]))
            peaks = [
                float(row["peak"])
                for row in rows("memory")
                if row["model"] == model and int(row["batch"]) == size
            ]
            self.assertEqual(len(peaks), 3)
            self.assertEqual(max(peaks), float(budget["peak_mib"]))
        self.assertFalse(calls)


if __name__ == "__main__":
    unittest.main()
