"""Public cross-checks for returned candidate effects and planned L4 coverage."""

import unittest
from collections import Counter

import numpy as np

from tools.retention import rows


class CandidateTest(unittest.TestCase):
    def test_frames_and_capacity(self):
        capacity = rows("candidates/capacity.csv")
        images = [r["image"] for r in capacity]
        self.assertEqual(len(set(images)), 5000)
        self.assertLess(max(float(r["last"]) for r in capacity), 0.10)
        self.assertEqual(sum(int(r["n001"]) == 300 for r in capacity), 2127)
        support = [r for r in rows("upgrade/support.csv") if r["iou"] == "50"]
        filled = Counter(r["image"] for r in support if r["filled"] == "1")
        sample = rows("candidates/sample.csv")
        self.assertEqual(len(filled), 213)
        self.assertEqual(len(sample), len({r["image"] for r in sample}))
        self.assertEqual(
            filled,
            {r["image"]: int(r["target_gt"]) for r in sample if int(r["target_gt"])},
        )
        draw = np.random.default_rng(11901).permutation(images)
        for name, expected in (("population", draw[:512]), ("parity", draw[512:576])):
            self.assertEqual(
                {r["image"] for r in sample if r[name] == "1"}, set(expected)
            )
        for r in sample:
            self.assertEqual(images[int(r["position"])], r["image"])

    def test_attribution(self):
        losses = rows("candidates/loss_trace.csv")
        persistent = [r for r in losses if r["status_001"] != "matched"]
        self.assertEqual(len(persistent), 480)
        self.assertEqual(
            sum(
                int(r["category_n001"]) >= 100 and r["filled"] == "1"
                for r in persistent
            ),
            11,
        )
        self.assertEqual(sum(r["status_all"] == "no_box" for r in persistent), 423)
        changes = Counter(
            (r["arm"], r["rule"], r["iou"], r["action"])
            for r in rows("candidates/old_changes.csv")
        )
        effects = rows("candidates/effects.csv")
        base = {(r["rule"], r["iou"]): r for r in effects if r["arm"] == "returned"}
        for r in effects:
            rule = r["rule"]
            if rule.startswith(("floor", "all")):
                rule = "floor"
            before = base[rule.removesuffix("_300"), r["iou"]]
            for name, added, removed in (
                ("common", "old_recovered", "old_reverse"),
                ("tp", "recovered", "reverse"),
                ("fp", "added_fp", "removed_fp"),
            ):
                self.assertEqual(
                    int(r[name]) - int(before[name]), int(r[added]) - int(r[removed])
                )
            for action, key in (("save", "old_recovered"), ("lose", "old_reverse")):
                self.assertEqual(
                    int(r[key]), changes[r["arm"], r["rule"], r["iou"], action]
                )
            self.assertEqual(
                int(r["alerts"]),
                sum(int(r[k]) for k in ("trimmed", "ignored", "tp", "fp")),
            )
        for rule, suffix in (
            ("0.15", "15"),
            ("0.1", "10"),
            ("floor", "001"),
            ("all", "all"),
        ):
            self.assertEqual(
                int(base[rule, "50"]["old_lost"]),
                sum(r["status_" + suffix] != "matched" for r in losses),
            )
        for r in rows("upgrade/counts.csv"):
            if r["by"] == "all" and r["policy"] in ("global", "class"):
                ref = base[
                    "oof" if r["policy"] == "global" else "locked_class", r["iou"]
                ]
                for field in ("tp", "fp", "common", "alerts", "ignored", "trimmed"):
                    self.assertEqual(ref[field], r[field])
