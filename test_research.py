"""Cross-check the recovered and illustrated measurements against their source runs."""

import csv
import json
from pathlib import Path
import unittest

import numpy as np
from spatial import grids

ROOT = Path(__file__).parent


def records(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class ResearchTests(unittest.TestCase):
    def test_profiles(self):
        old = records("results/history/prototype.csv")
        new = records("results/history/priority.csv")
        self.assertEqual(
            [r["operator"] for r in old[11:14]],
            ["MemcpyToHost", "ArgMax", "MemcpyFromHost"],
        )
        self.assertEqual(old[12]["provider"], "CPUExecutionProvider")
        self.assertEqual(json.loads(old[12]["input_shapes"]), [{"float": [72, 33600]}])
        self.assertEqual(len(new), 22)
        self.assertEqual({r["provider"] for r in new}, {"CUDAExecutionProvider"})

    def test_precision(self):
        rows = records("results/history/precision72.csv")
        self.assertEqual(len(rows), 256)
        for q in records("model/native/quality.csv"):
            if q["variant"] == "ort32":
                continue
            run = [r for r in rows if r["backend"] == q["variant"]]
            self.assertEqual(len({r["image"] for r in run}), 128)
            for col, fields in [
                ("lost", ["missing_ids"]),
                ("added", ["extra_ids"]),
                ("near_cutoff", ["missing_near_cutoff", "extra_near_cutoff"]),
            ]:
                self.assertEqual(
                    sum(int(r[f]) for r in run for f in fields), int(q[col])
                )
            self.assertEqual(
                sum(r["missing_after_nms"] == r["extra_after_nms"] == "0" for r in run),
                int(q["same_post_nms_ids_images"]),
            )

    def test_grids(self):
        scores = np.zeros((1, 2, 2, 3, 80))
        scores[0, 0, 0, 2, 1] = 1
        gate = np.zeros((1, 2, 2, 3))
        feat = np.zeros((1, 4, 2, 3))
        zero = [None, scores, gate, feat] * 4
        exact = [None, None, gate - 2, feat + 3] * 4
        maps = dict(grids(zero, exact))
        self.assertEqual(list(maps), [12, 15, 18, 21])
        wins, g, f = maps[12]
        np.testing.assert_array_equal(wins, [[0, 0, 0.5], [0, 0, 0]])
        np.testing.assert_array_equal(g, 2)
        np.testing.assert_array_equal(f, 3)

    def test_cases(self):
        raw = {
            (int(r["image"]), r["case"]): r
            for r in records("results/attention/attention.csv")
        }
        control = json.loads((ROOT / "results/attention/control.json").read_text())
        for num in (42, 165):
            data = json.loads((ROOT / f"results/spatial/case-{num}.json").read_text())
            base = data["cases"]["exact"]["kept"]
            for k, case in data["cases"].items():
                if num == 42:
                    self.assertEqual(case["kept"], control[k]["kept"])
                self.assertEqual(
                    len({r[0] for r in base} ^ {r[0] for r in case["kept"]}),
                    int(raw[num, k]["after_diff"]),
                )
            row = raw[num, "zero"]
            for block, b in data["blocks"].items():
                prefix = f"b{block}_"
                self.assertAlmostEqual(
                    b["win_fraction"],
                    int(row[prefix + "pad_wins"]) / int(row[prefix + "slots"]),
                )
                for key, field in [
                    ("peak_gate", "gate_delta"),
                    ("peak_feature", "feature_delta"),
                ]:
                    self.assertAlmostEqual(b[key], float(row[prefix + field]), places=6)
