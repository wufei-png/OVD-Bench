"""Cross-check the recovered and illustrated measurements against their source runs."""

import csv
from collections import Counter
import json
from pathlib import Path
import unittest

import numpy as np
import rebuild_report
from rebuilds import build_order, schedule, settings
from spatial import grids
from study_report import difference, latency, summarize

ROOT = Path(__file__).parent


def records(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


class ResearchTests(unittest.TestCase):
    def test_rebuild_schedule(self):
        names = list(range(128))
        order = list(build_order())
        self.assertEqual(len(set(order)), 18)
        for start in (0, 6, 12):
            self.assertEqual(
                len({plan.rsplit("-", 1)[0] for plan in order[start : start + 6]}), 6
            )
        for model, count, plans in settings():
            expected = 12 if model == "world" and count == 80 else 6
            self.assertEqual(len(plans), expected)
            calls = list(schedule(names, plans))
            slots = Counter((position, plan) for _, _, position, plan in calls)
            self.assertEqual(len(slots), expected**2)
            self.assertEqual(set(slots.values()), {768 // expected})
            positions = {(repeat, name, plan): pos for repeat, name, pos, plan in calls}
            for repeat, name, position, plan in calls:
                self.assertEqual(
                    position + positions[repeat ^ 1, name, plan], expected - 1
                )

    def test_rebuild_results(self):
        builds = records("results/rebuilds/builds.csv")
        rebuild_report.validate_builds(builds)
        with self.assertRaises(ValueError):
            rebuild_report.validate_builds(
                [dict(builds[0], graph_sha256="0" * 64), *builds[1:]]
            )
        images = records("results/rebuilds/images.csv")
        calls = records("results/rebuilds/calls.csv")
        tactics = records("results/rebuilds/tactics.csv")
        self.assertEqual(len(images), 111 * 128)
        self.assertEqual(len(calls), 30 * 768)
        agreement, latency = rebuild_report.summarize(images, calls, tactics)
        for name, rows in (("agreement", agreement), ("latency", latency)):
            self.assertEqual(
                [{key: str(value) for key, value in row.items()} for row in rows],
                records(f"results/rebuilds/{name}.csv"),
            )
        self.assertCountEqual(
            [(row["plan"], row["k"]) for row in records("results/rebuilds/ap.csv")],
            [(plan, "80") for plan in build_order()],
        )
        for changes in (
            dict(ordered_us="nan"),
            dict(position="1"),
            dict(candidates="-1"),
        ):
            with self.assertRaises(ValueError):
                rebuild_report.summarize(
                    images, [dict(calls[0], **changes), *calls[1:]], tactics
                )
        with self.assertRaises(ValueError):
            rebuild_report.summarize(images[:-1], calls, tactics)
        with self.assertRaises(ValueError):
            rebuild_report.summarize(images, calls, tactics + tactics[:1])

    def test_study_agreement(self):
        for study, count in (("padding", 150), ("batch", 40)):
            images = records(f"results/{study}/images.csv")
            self.assertEqual(len(images), count * 128)
            summary = summarize(study, images)
            expected = records(f"results/{study}/agreement.csv")
            self.assertEqual(
                [{key: str(value) for key, value in row.items()} for row in summary],
                expected,
            )
            for row in summary:
                reference, variant = row["reference"], row["variant"]
                if reference == variant or (
                    row["k"] == "80"
                    and (reference, variant)
                    in (
                        ("exact", "zero"),
                        ("exact", "repeat"),
                        ("mask", "zero_control"),
                        ("mask", "repeat_control"),
                    )
                ):
                    self.assertEqual(row["changed_ids"], 0)
                    self.assertEqual(row["changed_records"], 0)
                    self.assertEqual(row["changed_nms"], 0)
                    self.assertEqual(row["max_score_delta"], 0)
            with self.assertRaises(ValueError):
                summarize(study, images[:-1])
            with self.assertRaises(ValueError):
                summarize(study, images + [images[0]])

    def test_fp32_padding_replay(self):
        images = records("results/padding/images.csv")
        for model in ("world", "yoloe"):
            old = {
                (row["image"], row["k"], row["pad"]): (
                    row["candidate_ids_match"] == "1",
                    row["post_nms_ids_match"] == "1",
                )
                for row in records(f"results/open/{model}-padding.csv")
            }
            current = {
                (row["image"], row["k"], row["variant"]): (
                    row["lost"] == row["added"] == "0",
                    row["lost_nms"] == row["added_nms"] == "0",
                )
                for row in images
                if row["model"] == model
                and row["backend"] == "ort32"
                and row["reference"] == "exact"
                and row["variant"] in ("zero", "repeat")
            }
            self.assertEqual(old, current)

    def test_batch_timing(self):
        images = records("results/batch/images.csv")
        names = sorted({row["image"] for row in images})
        exports = records("results/batch/export.csv")
        self.assertEqual(len(exports), 480)
        self.assertEqual(
            {(row["model"], int(row["batch"]), row["first_image"]) for row in exports},
            {
                (model, size, name)
                for model in ("world", "yoloe")
                for size in (1, 2, 4, 8)
                for name in names[::size]
            },
        )
        self.assertTrue(
            all(
                float(row[field]) == 0
                for row in exports
                for field in ("max_box_delta", "max_score_delta")
            )
        )
        calls = records("results/batch/calls.csv")
        self.assertEqual(len(calls), 5760)
        rows = latency(calls, images)
        self.assertEqual(
            [{key: str(value) for key, value in row.items()} for row in rows],
            records("results/batch/latency.csv"),
        )
        self.assertTrue(all(row["images"] == 512 for row in rows))
        self.assertEqual(
            {(row["model"], row["backend"], str(row["batch"])) for row in rows},
            {
                (row["model"], row["backend"], row["batch"])
                for row in records("results/batch/ap.csv")
            },
        )
        for field, value in (("position", "1"), ("boxes", "-1"), ("nms_end_us", "nan")):
            with self.assertRaises(ValueError):
                latency([dict(calls[0], **{field: value}), *calls[1:]], images)

    def test_score_delta_and_box_matches(self):
        base = np.array([[1, 2, 0.75, 10, 10, 4, 4]], np.float32)
        other = base.copy()
        other[0, 2] = 0.5
        self.assertEqual(difference(base, other)["max_score_delta"], 0.25)
        other[0, 0] = 3
        result = difference(base, other)
        self.assertEqual(result["max_score_delta"], "")
        self.assertEqual(result["matched_iou50"], 1)
        self.assertEqual(result["lost_nms"], 1)
        self.assertEqual(result["added_nms"], 1)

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
