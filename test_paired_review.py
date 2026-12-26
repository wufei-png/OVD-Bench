"""Check the post hoc tables using only the public v1.16 evidence."""

import csv
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from test_paired_results import rows


def review(name):
    path = Path(__file__).parent / "results" / "review" / (name + ".csv")
    with path.open() as source:
        yield from csv.DictReader(source)


def key(row):
    return tuple(row[name] for name in ("image", "category", "annotation", "iou"))


class Review(unittest.TestCase):
    def test_backend_ledger(self):
        expected = defaultdict(set)
        for row in rows("traces"):
            if row["cutoff"] == "0.15":
                expected[row["reference"], row["variant"], row["transition"]].add(
                    key(row)
                )
        events = list(review("backend_events"))
        self.assertEqual(
            len({(row["model"], row["active"], key(row)) for row in events}),
            len(events),
        )
        for row in rows("agreement"):
            left, right = row["reference"], row["variant"]
            family, model, engine, case = left.split("-")
            other, _, backend, variant = right.split("-")
            if family != other or family[0] == "A":
                continue
            if family == "B80":
                if case != "1" or variant != "1":
                    continue
                case = variant = "exact"
            for direction, pair in (("loss", "10"), ("gain", "01")):
                actual = {
                    key(item)
                    for item in events
                    if item["model"] == model
                    and item["active"] == family[1:]
                    and item[engine + "_" + case] + item[backend + "_" + variant]
                    == pair
                }
                self.assertEqual(actual, expected[left, right, direction])

    def test_recurrence(self):
        groups = defaultdict(set)
        for row in rows("traces"):
            if (
                row["cutoff"] == "0.15"
                and row["reference"].startswith("V1-world-")
                and row["reference"].endswith("-zero")
                and row["variant"].endswith("-repeat")
            ):
                engine = row["reference"].split("-")[2]
                direction = "gain" if row["transition"] == "loss" else "loss"
                groups[row["iou"], engine].add((key(row), direction))
        for iou, shared, unique, reversed_count in (
            ("0.5", 60, 148, 0),
            ("0.75", 42, 153, 3),
        ):
            sets = [groups[iou, engine] for engine in ("ort32", "ort16", "trt16")]
            self.assertEqual(len(set.intersection(*sets)), shared)
            union = set.union(*sets)
            self.assertEqual(len({item for item, _ in union}), unique)
            self.assertEqual(len(union) - unique, reversed_count)
            actual = [
                row
                for row in review("overlap")
                if row["model"] == "world"
                and row["active"] == "1"
                and row["iou"] == iou
                and row["contrast"] == "repeat_to_zero"
                and row["executions"] == "ort32/ort16/trt16"
            ]
            self.assertEqual(len(actual), 2)
            for row in actual:
                self.assertEqual(int(row["reversed"]), reversed_count)
                for field, group in (
                    ("union", union),
                    ("shared", set.intersection(*sets)),
                ):
                    self.assertEqual(
                        int(row[field]),
                        sum(direction == row["direction"] for _, direction in group),
                    )

    def test_crossed_outcomes(self):
        events = list(review("decoder_events"))
        self.assertEqual(len(set(map(key, events))), len(events))
        expected = {
            key(row): row["transition"]
            for row in rows("traces")
            if row["reference"] == "A1-world-ort32-mask"
            and row["variant"] == "A1-world-ort32-zero_control"
            and row["cutoff"] == "0.15"
        }
        actual = {
            key(row): "loss" if row["hit_0000"] == "1" else "gain"
            for row in events
            if row["hit_0000"] != row["hit_1111"]
        }
        self.assertEqual(actual, expected)
        for row in review("decoder"):
            low = row["setting"].startswith("low_")
            before = "hit_low_mask" if low else "hit_0000"
            after = "hit_" + row["setting"]
            pairs = Counter(
                event[before] + event[after]
                for event in events
                if event["iou"] == row["iou"]
            )
            self.assertEqual(
                (pairs["10"], pairs["01"]), (int(row["lost"]), int(row["gained"]))
            )
            self.assertEqual(
                sum(
                    int(row[name]) for name in ("retained", "lost", "gained", "missed")
                ),
                10777,
            )
        for iou, counts in (("0.5", (91, 3, 2, 0)), ("0.75", (64, 21, 1, 4))):
            switches = Counter(
                (row["hit_1100"] == row["hit_1111"], row["hit_0011"] == row["hit_1111"])
                for row in events
                if row["iou"] == iou and key(row) in actual
            )
            self.assertEqual(
                tuple(switches[pair] for pair in ((1, 0), (0, 1), (1, 1), (0, 0))),
                counts,
            )


if __name__ == "__main__":
    unittest.main()
