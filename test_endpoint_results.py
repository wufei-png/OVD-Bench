"""Check v1.17 public ledgers without the private inference archives."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from tools.endpoint_budget import FIELDS, MODES, Study, thresholds

ROOT = Path(__file__).parent / "results" / "endpoints"


def rows(name):
    with (ROOT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


class EndpointResults(unittest.TestCase):
    def test_threshold_groups(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.6, 0.6, 0.5])
        gt = np.array([1, -1, 0, 2, 0, 0, 0])
        weights = np.array([1, 1, 0, 2, 1, 1, 3])
        self.assertEqual(thresholds(scores, gt, weights, 1, 2), (0.8, 0.6))
        self.assertEqual(thresholds(scores, gt, weights, 2, 3), (0.6, 0.6))
        with self.assertRaises(ValueError):
            thresholds(scores, gt, weights, 2, 4)

    def test_budget_replay(self):
        study = Study()
        weights = np.ones(5000, int)
        cuts = study.cuts(weights)
        point = study.measure(weights, cuts)
        summary = rows("budget/summary")
        self.assertEqual(len(summary), 6 * 81)
        for row in summary:
            observed = point[MODES.index(row["mode"]), int(row["category"])]
            np.testing.assert_array_equal(observed, [int(row[key]) for key in FIELDS])
        baseline = [
            row
            for row in rows("counts")
            if row["cutoff"] == "0.15"
            and row["iou"] == "50"
            and row["group"] == "category"
        ]
        for row in baseline:
            actual = dict(zip(FIELDS, point[0, int(row["category"])], strict=True))
            for key in (
                "gt",
                "lost",
                "gained",
                "common",
                "missed",
                "v8_fp",
                "delta_fp",
            ):
                self.assertEqual(actual[key], int(row[key]))
        for row in rows("budget/folds"):
            fold = int(row["fold"])
            threshold = float(row["threshold"])
            self.assertEqual(threshold, cuts[MODES.index(row["mode"]), fold])
            train = study.fold != fold
            if row["mode"] == "oof_fp":
                scores = study.score[train & (study.gt == 0)]
                limit = int(row["train_v8_fp"])
                self.assertLessEqual(np.sum(scores >= threshold), limit)
                next_score = study.score[train & (study.score < threshold)].max()
                self.assertGreater(np.sum(scores >= next_score), limit)
            else:
                scores = study.score[train & (study.gt > 0)]
                target = int(row["train_v8_tp"])
                self.assertGreaterEqual(np.sum(scores >= threshold), target)
                self.assertLess(np.sum(scores > threshold), target)
        for mode in ("oof_fp", "oof_tp"):
            folds = [row for row in rows("budget/folds") if row["mode"] == mode]
            self.assertEqual(sorted(int(row["fold"]) for row in folds), list(range(5)))
            np.testing.assert_array_equal(
                point[MODES.index(mode), 0],
                [sum(int(row[key]) for row in folds) for key in FIELDS],
            )

    def test_max_dets_order(self):
        report = (ROOT.parents[1] / "V1_17_RESULTS.md").read_text()
        for floor in ("0.15", "0.001"):
            excluded = rows("trim-" + floor)
            totals = [
                sum(int(row["trimmed"]) for row in excluded if row["tag"] == tag)
                for tag in ("yoloe", "yoloe26")
            ]
            self.assertIn(f"| {totals[0]:,} / {totals[1]:,} |", report)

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
