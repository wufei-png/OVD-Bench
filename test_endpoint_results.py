"""Check v1.17 public ledgers without the private inference archives."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "results" / "endpoints"


def rows(name):
    with (ROOT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


class EndpointResults(unittest.TestCase):
    def test_case(self):
        cases = rows("case")
        self.assertEqual(len(cases), 40)
        for source in ("native", "exported"):
            capped, full = [
                row for row in cases if row["source"] == source and row["iou"] == "0.6"
            ]
            self.assertEqual((capped["location"], full["location"]), ("-1", "32662"))
            self.assertEqual(
                (full["anchor_rank"], full["global_rank"], full["category_rank"]),
                ("270", "393", "19"),
            )
            self.assertAlmostEqual(float(full["overlap"]), 0.641878, places=6)
            for field, change in (
                ("tp", 1),
                ("fp", 94),
                ("trimmed", 32),
                ("ignored", 0),
            ):
                self.assertEqual(int(full[field]) - int(capped[field]), change)

    def test_ledgers(self):
        counts = rows("counts")
        intervals = rows("interval")
        for cutoff in ("0.15", "0.001"):
            score = json.loads((ROOT / f"score-{cutoff}.json").read_text())
            geometry = rows("geometry-" + cutoff)
            labels = [row for row in rows("labels") if row["cutoff"] == cutoff]
            self.assertEqual(
                sum(int(row["trimmed"]) for row in labels),
                score["counts"]["yoloe26_trimmed"],
            )
            self.assertEqual(
                sum(
                    int(row[field])
                    for row in labels
                    if row["group"] == "extra"
                    for field in ("empty", "trimmed", "evaluated")
                ),
                score["counts"]["extra_classes"],
            )
            self.assertEqual(len({row["image"] for row in geometry}), 5000)
            for field, total in score["counts"].items():
                self.assertAlmostEqual(
                    sum(float(row[field]) for row in geometry), total
                )
            gt = np.loadtxt(
                ROOT / f"gt-{cutoff}.csv", delimiter=",", skiprows=1, dtype=int
            )
            self.assertEqual(len(np.unique(gt[:, 2])), len(gt))
            self.assertEqual(gt.shape[1], 23)
            for column in range(10):
                iou = str(50 + 5 * column)
                cells = [
                    row
                    for row in counts
                    if row["cutoff"] == cutoff and row["iou"] == iou
                ]
                (overall,) = [row for row in cells if row["group"] == "all"]
                left, right = gt[:, 3 + column] >= 0, gt[:, 13 + column] >= 0
                self.assertEqual(
                    sum(int(row["tp" + iou]) for row in labels), right.sum()
                )
                for field, mask in zip(
                    ("common", "lost", "gained", "missed"),
                    (left & right, left & ~right, ~left & right, ~left & ~right),
                    strict=True,
                ):
                    self.assertEqual(mask.sum(), int(overall[field]))
                for field in (
                    "gt",
                    "common",
                    "lost",
                    "gained",
                    "missed",
                    "v8_fp",
                    "ranked_fp",
                ):
                    for subset in (("category",), ("filled", "unfilled")):
                        self.assertEqual(
                            sum(
                                int(row[field])
                                for row in cells
                                if row["group"] in subset
                            ),
                            int(overall[field]),
                        )
                if cutoff == "0.15":
                    record = intervals[column]
                    self.assertEqual(record["iou"], iou)
                    for field, name in (
                        ("lost", "loss"),
                        ("gained", "gain"),
                        ("net", "net"),
                    ):
                        self.assertAlmostEqual(
                            float(record[name]), int(overall[field]) / len(gt)
                        )
        (ap,) = rows("ap_delta")
        self.assertEqual(int(ap["valid"]), 2000)
        primary = json.loads((ROOT / "score-0.15.json").read_text())
        self.assertAlmostEqual(float(ap["delta"]), primary["delta_pp"]["ap"], places=6)

    def test_timing(self):
        times = rows("times")
        geometry = rows("geometry-0.15")
        self.assertEqual(
            [row["image"] for row in times], [row["image"] for row in geometry]
        )
        latency = json.loads((ROOT / "latency.json").read_text())
        left, right = [
            np.array(
                [int(row[tag + "_" + suffix]) for row in times for suffix in ("a", "b")]
            )
            / 1e6
            for tag in ("v8", "ranked")
        ]
        for percentile in (50, 95):
            self.assertAlmostEqual(
                np.percentile(right - left, percentile),
                latency["ms"][f"delta_p{percentile}"][0],
            )
            self.assertAlmostEqual(
                np.percentile(right, percentile) - np.percentile(left, percentile),
                latency["ms"][f"diff_p{percentile}"][0],
            )
        payload = 4 + 28 * np.array([int(row["v8_candidates"]) for row in geometry])
        self.assertAlmostEqual(
            payload.mean(), latency["yoloe"]["payload_estimate"]["mean"]
        )
        self.assertEqual(
            latency["payload_26_vs_v8"],
            dict(
                smaller=sum(payload > 7200),
                equal=sum(payload == 7200),
                larger=sum(payload < 7200),
            ),
        )
