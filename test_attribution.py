"""Public cross-checks independent of the private candidate captures."""

import unittest
from collections import Counter

import numpy as np

from tools.retention import rows


def data(name):
    return rows(f"attribution/{name}.csv")


class AttributionTest(unittest.TestCase):
    def test_budget_transfer(self):
        records = rows("candidates/transfer.csv")
        self.assertEqual(len(records), 80)
        for r in records:
            self.assertEqual(r["raw_cost_shared"], r["both_cost_shared"])
            self.assertEqual(
                int(r["both_hits"]) - int(r["class_hits"]),
                int(r["saved"]) - int(r["lost"]),
            )
        for name in ("class", "both"):
            hit, old = np.array(
                [[int(r[name + "_hits"]), int(r["old"])] for r in records]
            ).T
            point = {
                r["metric"]: float(r["point"])
                for r in rows("candidates/transfer_intervals.csv")
                if r["contrast"] == name
            }
            self.assertAlmostEqual(point["micro_pp"], 100 * hit.sum() / old.sum(), 6)
            supported = old > 0
            self.assertEqual(supported.sum(), 79)
            self.assertAlmostEqual(
                point["macro_pp"], 100 * np.mean(hit[supported] / old[supported]), 6
            )

    def test_paths(self):
        sample = {r["image"]: r for r in rows("candidates/sample.csv")}
        selected = {r["image"]: r for r in data("selection")}
        self.assertEqual(sample.keys(), selected.keys())
        for r in data("counts"):
            self.assertEqual(int(r["append"]), int(selected[r["image"]]["eligible"]))
            self.assertEqual(int(r["base"]), min(int(r["append"]), 300))
        traces = data("paths")
        target = {
            r["gt"]: r
            for r in rows("candidates/loss_trace.csv")
            if r["filled"] == "1" and r["status_001"] != "matched"
        }
        recovery = []
        for r in traces:
            if r["iou"] == "50" and r["gt"] in target:
                self.assertEqual(r["persistent"], "1")
                self.assertNotEqual(r["base"][0], "H")
                if r["append"][0] == "H":
                    recovery.append(r["image"])
                    self.assertLess(int(target[r["gt"]]["category_n001"]), 100)
        self.assertEqual((len(recovery), len(set(recovery))), (25, 24))
        by_frame = {}
        for frame in ("population", "target_gt"):
            for level in ("50", "75"):
                by_frame[frame, level] = [
                    r
                    for r in traces
                    if int(sample[r["image"]][frame]) and r["iou"] == level
                ]
        for r in data("effects"):
            if r["cap"] != "100" or r["rule"] not in ("0.001", "0.1", "0.15"):
                continue
            j = ("0.001", "0.1", "0.15").index(r["rule"])
            subset = by_frame[r["group"], r["iou"]]
            self.assertEqual(len(subset), int(r["old"]))
            self.assertEqual(
                sum(t[r["arm"]][j] == "H" for t in subset), int(r["common"]), r
            )

    def test_paired_accounting(self):
        effects = {
            (r["group"], r["arm"], r["rule"], r["cap"], r["iou"]): r
            for r in data("effects")
        }
        for r in data("changes"):
            after = effects[r["group"], r["arm"], r["rule"], r["cap"], r["iou"]]
            before = effects[r["group"], r["vs"], r["vs_rule"], r["vs_cap"], r["iou"]]
            for total, gain, loss in (
                ("common", "old_recovered", "old_reverse"),
                ("tp", "recovered", "reverse"),
                ("fp", "added_fp", "removed_fp"),
            ):
                self.assertEqual(
                    int(after[total]) - int(before[total]), int(r[gain]) - int(r[loss])
                )
        old = data("old")
        paired = data("paired")
        self.assertEqual(len(paired), 512)
        for level in ("50", "75"):
            for name, arm, rule in (
                ("base", "base", "oof"),
                ("class", "base", "class"),
                ("delete_nms", "delete_nms", "oof"),
                ("proxy_nms", "proxy_nms", "oof"),
            ):
                hits = Counter(
                    r["image"]
                    for r in old
                    if r["iou"] == level and int(r[arm + "_" + rule]) >= 0
                )
                self.assertEqual(
                    sum(hits.values()),
                    int(effects["population", arm, rule, "100", level]["common"]),
                )
                for r in paired:
                    self.assertEqual(hits[r["image"]], int(r[name + "_common" + level]))
        self.assertTrue(all(r["delete_nms_oof"] == r["proxy_nms_oof"] for r in old))

    def test_false_ids(self):
        patterns = data("patterns")
        sample = {r["image"]: r for r in rows("candidates/sample.csv")}
        counts = Counter()
        for r in data("false"):
            entries = dict(pair.split(":") for pair in r["pairs"].split())
            self.assertEqual(len(entries), len(r["pairs"].split()))
            for group in ("population", "target_gt"):
                if int(sample[r["image"]][group]):
                    counts.update((group, int(pattern)) for pattern in entries.values())
        arms = list(data("counts")[0])[3:]
        arms.extend([k + "_nms" for k in arms])
        for r in data("effects"):
            column = ("" if r["cap"] == "100" else "tail_") + r["rule"] + "_" + r["iou"]
            bit = 1 << arms.index(r["arm"])
            total = sum(
                counts[r["group"], j]
                for j, pattern in enumerate(patterns)
                if int(pattern[column]) & bit
            )
            self.assertEqual(total, int(r["fp"]), r)
