"""CPU fixtures for the two YOLOE output contracts."""

import csv
import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from check_generations import compare, inspect_pair, remap, selection
from deployment_quality import geometry, multiplicity, trims
from deployment_run import audit, gt_delta
from deployment_timing import association, paired, traffic
from drift_review import CONTROLS, PAIRS, difference
from generation_run import CASES, TAGS, schedule, verify_bound, verify_records
from generation_review import public_row, summarize
from open_runtime import Runtime, ranked_rows
from score_review import decompose, sigmoid


def fixture():
    dense = np.zeros((9, 33600), np.float32)
    dense[:4, :301] = np.arange(301) + np.array([[1], [2], [9], [14]])
    dense[4, :301] = np.linspace(0.8, 0.0002, 301)
    dense[5, 0] = 0.9
    dense[4, 298:301] = [0.0005, 0.0005, 0.0004]
    anchors = np.r_[0, :299]
    labels = np.zeros(300, int)
    labels[0] = 1
    rows = np.column_stack((dense[:4, anchors].T, dense[4 + labels, anchors], labels))
    return dense, rows.astype(np.float32)[None]


class GenerationTest(unittest.TestCase):
    def test_endpoint_limits(self):
        _, rows = fixture()
        self.assertEqual(
            multiplicity(rows[0]),
            dict(unique_boxes=299, multi_boxes=1, extra_classes=1),
        )
        self.assertEqual(
            trims([{"category_id": 2}] * 100 + [{"category_id": 3}] * 104), {3: 4}
        )

    def test_latency_estimands(self):
        times = np.tile(
            np.array([[1, 2, 4, 8], [8, 4, 2, 1]])[:, None, None, :], (1, 2, 125, 1)
        )
        result = paired(times)
        self.assertEqual(result["diff_p95"], [0, 0, 0])
        self.assertEqual(result["delta_p95"], [7, 7, 7])

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "needs COCO")
    def test_endpoint_outcomes(self):
        from endpoint_stats import outcomes

        first = np.full((2, 13), -1)
        second = first.copy()
        first[0, 3:] = 0
        second[:, 10] = 42
        result = outcomes(first, second).sum(0)
        np.testing.assert_array_equal(result[7], [1, 0, 1, 0])
        np.testing.assert_array_equal(result[9], [0, 1, 0, 1])
        second[1, 2] = 1
        with self.assertRaises(ValueError):
            outcomes(first, second)

    def test_stride16_evidence(self):
        root = Path(__file__).parent / "results"
        with (root / "deployment" / "cases.csv").open() as source:
            cases = [
                row
                for row in csv.DictReader(source)
                if row["tag"] == "yoloe26" and row["case"] == "all"
            ]
        selected = sorted(cases, key=lambda row: float(row["score"]), reverse=True)[:3]
        with (root / "score_trace" / "peaks.csv").open() as source:
            peaks = list(csv.DictReader(source))
        with (root / "score_trace" / "channels.csv").open() as source:
            channels = list(csv.DictReader(source))
        for case, peak in zip(selected, peaks, strict=True):
            self.assertEqual(case["image"], peak["image"])
            self.assertEqual(float(case["score"]), abs(float(peak["error"])))
            self.assertEqual(
                int(case["score_anchor"]),
                25600 + 80 * int(peak["row"]) + int(peak["column"]),
            )
            rows = [row for row in channels if row["image"] == peak["image"]]
            self.assertEqual([int(row["label"]) for row in rows], list(range(80)))
            for row in rows:
                delta = float(row["cuda_logit"]) - float(row["native_logit"])
                total = sum(
                    float(row[key])
                    for key in ("input_feature", "projection", "text", "arithmetic")
                )
                self.assertAlmostEqual(total, delta, places=10)
                self.assertGreater(delta * float(row["input_feature"]), 0)
                self.assertLess(
                    abs(
                        float(row["exported"])
                        - float(row["native"])
                        - float(row["sigmoid_delta"])
                    ),
                    1e-7,
                )
        matches = json.loads((root / "score_trace" / "matches.json").read_text())
        for floor in ("0.15", "0.001"):
            for side in ("native", "exported"):
                racket = matches["323496"][floor][side]
                self.assertEqual(racket["hits"], [0.85])
                self.assertEqual(racket["owner_rank"][7], racket["rank"])

    def test_score_mechanism(self):
        np.testing.assert_allclose(
            sigmoid(np.array([-np.log(3), 0, np.log(3)])), [0.25, 0.5, 0.75]
        )
        data = dict(
            native_visual=np.array([1, 0]),
            hybrid=np.array([2, 0]),
            cuda_visual=np.array([2, 1]),
            native_text=np.eye(2),
            cuda_text=np.eye(2)[::-1],
            native_logits=np.array([1, -1]),
            cuda_logits=np.array([1.01, 3]),
        )
        parts, first, last = decompose(data, dict(log_scale=np.log(2), bias=-1))
        np.testing.assert_allclose(parts["input_feature"], [2, 0])
        np.testing.assert_allclose(parts["projection"], [0, 2])
        np.testing.assert_allclose(parts["text"], [-2, 2])
        np.testing.assert_allclose(parts["arithmetic"], [0.01, 0])
        np.testing.assert_allclose(first, [0, 0])
        np.testing.assert_allclose(last, [-0.01, 0])

    def test_rejected_holdout_evidence(self):
        root = Path(__file__).parent / "results" / "deployment"
        with (root / "cases.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with (root / "binding.csv").open() as stream:
            bindings = list(csv.DictReader(stream))
        images = {row["image"] for row in rows}
        with (root.parent / "generations" / "cases.csv").open() as stream:
            self.assertTrue(
                images.isdisjoint(row["image"] for row in csv.DictReader(stream))
            )
        self.assertEqual(len(images), 64)
        self.assertEqual(len(rows), 768)
        self.assertEqual(
            {(row["tag"], row["image"], row["case"]) for row in rows},
            {(tag, image, case) for tag in TAGS for image in images for case in CASES},
        )
        status = json.loads((root / "holdout.json").read_text())
        self.assertEqual(status["dense"], {"numeric": 110})
        self.assertEqual(
            status["deployment"], {"score": 2, "final_0.15": 2, "final_0.001": 2}
        )
        rejected = [row for row in rows if row["deployment"]]
        self.assertEqual(len(rejected), 2)
        self.assertEqual({row["image"] for row in rejected}, {"323496", "301421"})
        for row in rejected:
            self.assertEqual((row["tag"], row["case"]), ("yoloe26", "all"))
            self.assertGreater(float(row["score"]), 0.0001)
            for floor in ("0.15", "0.001"):
                self.assertEqual(row["score"], row["final_score_" + floor])
        expected = {
            (row["tag"], row["image"]): row["output"]
            for row in rows
            if row["case"] == "all"
        }
        for entry in bindings:
            tag = entry["tag"]
            self.assertEqual(expected.pop((tag, entry["image"])), entry["output"])
            self.assertEqual(int(entry["host_bytes"]), 28 * int(entry["count"]))
            self.assertEqual(
                traffic(tag, int(entry["candidates"]), int(entry["host_bytes"])),
                (int(entry["raw_bytes"]), int(entry["payload_estimate"])),
            )
        self.assertFalse(expected)

    def test_endpoint_geometry(self):
        left = [{"bbox": [offset, 0, 10, 10], "category_id": 3} for offset in (0, 2)]
        right = [
            {"bbox": [2, 0, 10, 10], "category_id": 3},
            {"bbox": [3, 0, 10, 10], "category_id": 3},
        ]
        self.assertEqual(geometry(left, right), (2, 1))
        right[0]["category_id"] = 2
        self.assertEqual(geometry(left, right), (1, 1))
        self.assertEqual(geometry([], right), (0, 0))

    def test_deployment_union_and_dense_verdicts(self):
        dense = np.zeros((5, 33600), np.float32)
        other = dense.copy()
        other[0, 10] = 0.06
        for score, expected in ((0, []), (0.001, ["union_0.001", "final_0.001"])):
            dense[4, 10] = other[4, 10] = score
            pairs = (dense, None), (other, None)
            stats = inspect_pair(*pairs)
            audit(stats, *pairs, {}, "one")
            self.assertEqual(stats["failures"], ["numeric"])
            self.assertEqual(stats["deployment"], expected)
            self.assertEqual(stats["offending"][0][:2], [0, 10])
        dense[4, 10] = 0.00099
        stats = inspect_pair(*pairs)
        audit(stats, *pairs, {}, "one")
        self.assertIn("candidate_0.001", stats["deployment"])
        self.assertIn("union_0.001", stats["deployment"])
        other[4, 10] = 0.0008
        stats = inspect_pair(*pairs)
        audit(stats, *pairs, {}, "one")
        self.assertEqual(stats["deployment"], ["score"])

    def test_pre_cap_changes_and_gt_identity(self):
        dense, ranked = fixture()
        dense[4, 298:301] = [0.003, 0.002, 0.001]
        ranked[0, -1, 4] = 0.003
        other = dense.copy()
        other[4, 300] = 0.000999
        pairs = (dense, ranked), (other, ranked)
        stats = inspect_pair(*pairs)
        audit(stats, *pairs, {}, "five")
        self.assertEqual(stats["failures"], [])
        self.assertEqual(stats["deployment"], ["candidate_0.001"])
        self.assertEqual(stats["floors"]["0.001"]["lost"], [(300, 0)])
        delta = gt_delta(
            ([{1: 0}, {}], [set(), {(2, 3)}]), ([{1: 1}, {}], [set(), {(2, 4)}])
        )
        self.assertEqual(delta["50"]["changed"], [[1, 0, 1]])
        self.assertEqual(delta["75"]["fp_lost"], [(2, 3)])

    def test_return_payload(self):
        self.assertEqual(traffic("yoloe", 0, 0), (11289600, 4))
        self.assertEqual(traffic("yoloe", 257, 28), (11289600, 7200))
        self.assertEqual(traffic("yoloe26", 0, 0), (7200, 7200))
        self.assertEqual(traffic("yoloe26", 300, 8400), (7200, 7200))
        counts = np.array([[0, 257, 258]] * 2)
        self.assertAlmostEqual(association(counts, counts)["pearson"], 1)
        self.assertIsNone(association(counts * 0, counts)["pearson"])

    def test_drift_evidence(self):
        root = Path(__file__).parent / "results" / "generations"

        def read(name):
            with (root / name).open() as source:
                return list(csv.DictReader(source))

        rejected = {int(row["image"]) for row in read("locations.csv")}
        images = rejected | set(CONTROLS)
        self.assertEqual(len(images), 26)
        records = {
            (int(row["image"]), row["case"]): row
            for row in read("cases.csv")
            if row["tag"] == "yoloe"
        }
        samples = {(image, "all") for image in images} | {(41488, "one")}
        hashes = read("drift/hashes.csv")
        self.assertEqual(len(hashes), len(samples))
        self.assertEqual(
            {row["sample"]: row["cuda"] for row in hashes},
            {
                f"{image}-{case}": records[image, case]["output"]
                for image, case in samples
            },
        )
        for row in hashes:
            self.assertEqual(row["native"], row["adapter"])
        layers = read("drift/parameters.csv")
        self.assertEqual(len({row["conv"] for row in layers}), 64)
        self.assertEqual(sum(bool(row["bn"]) for row in layers), 60)
        rows = read("drift/contrasts.csv")
        expected = {
            (image, "1" if case == "one" else "80", "-".join(pair), floor)
            for image, case in samples
            for pair in PAIRS
            for floor in ("0.001", "0.15")
        }
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            image = int(row["image"])
            expected.remove((image, row["width"], row["pair"], row["cutoff"]))
            for key in (
                "score_over",
                "membership",
                "labels",
                "lost",
                "gained",
                "loss50",
                "gain50",
                "switch50",
                "fp_delta50",
                "loss75",
                "gain75",
                "switch75",
                "fp_delta75",
            ):
                self.assertEqual(int(row[key]), 0)
            if row["pair"] == "native-cuda":
                case = "one" if row["width"] == "1" else "all"
                original = records[image, case]
                for key in ("box", "score"):
                    self.assertEqual(row[key], original[key])
                self.assertEqual(float(row["box"]) > 0.05, image in rejected)
                self.assertLessEqual(float(row["union_box"] or 0), 0.05)
                self.assertLessEqual(float(row["final_box"] or 0), 0.05)
                self.assertEqual(
                    bool(int(row["reordered"])),
                    row["cutoff"] == "0.001" and image in {138550, 356428},
                )

    def test_drift_union_and_identity(self):
        delta = np.zeros((6, 3), np.float32)
        delta[0] = [0.001, 0.002, 1]
        delta[5, 1] = 0.01
        before = np.array([True, False, False])
        after = np.array([False, True, False])
        labels = np.array([0, 1, 0])
        values = np.zeros(5, np.float32)
        left = (
            before,
            labels,
            {(0, 0): values},
            [{1: 0, 2: -1}, {1: 0}],
            [{(1, 0)}, set()],
        )
        right = (
            after,
            labels[::-1] ^ 1,
            {(1, 0): values},
            [{1: -1, 2: 1}, {1: 1}],
            [{(1, 1)}, set()],
        )
        row = difference(delta, left, right)
        self.assertEqual(row["box_over"], 1)
        self.assertAlmostEqual(row["union_box"], 0.002)
        self.assertAlmostEqual(row["union_score"], 0.01)
        self.assertIsNone(row["final_box"])
        for key in ("membership", "labels", "union", "fp_delta50"):
            self.assertEqual(row[key], 2)
        for key in ("loss50", "gain50", "switch75", "lost", "gained"):
            self.assertEqual(row[key], 1)

    def test_drift_order_is_not_a_set_change(self):
        candidates = np.ones(2, bool)
        rows = {(index, 0): np.zeros(5) for index in range(2)}
        common = ([{}, {}], [set(), set()])
        row = difference(
            np.zeros((5, 2)),
            (candidates, candidates, rows, *common),
            (candidates, candidates, dict(reversed(rows.items())), *common),
        )
        self.assertEqual(row["reordered"], 1)
        self.assertEqual(row["lost"] + row["gained"], 0)
        self.assertEqual(row["final_box"], 0)

    def test_d64_evidence(self):
        root = Path(__file__).parent / "results" / "generations"
        summary = json.loads((root / "summary.json").read_text())
        with (root / "cases.csv").open() as source:
            cases = list(csv.DictReader(source))
        with (root / "binding.csv").open() as source:
            bound = list(csv.DictReader(source))
        with (root / "locations.csv").open() as source:
            locations = list(csv.DictReader(source))
        keys = {(row["tag"], row["image"], row["case"]): row for row in cases}
        self.assertEqual(len(keys), len(cases))
        self.assertEqual(len(keys), 768)
        images = {row["image"] for row in cases}
        self.assertEqual(len(images), 64)
        for tag in TAGS:
            for image in images:
                five = keys[tag, image, "five"]
                self.assertEqual(five["output"], keys[tag, image, "restore"]["output"])
                self.assertNotEqual(five["output"], keys[tag, image, "edit"]["output"])
            rows = [row for row in cases if row["tag"] == tag]
            for key, limit in (("box", 0.05), ("score", 1e-4)):
                values = [float(row[key]) for row in rows]
                self.assertEqual(max(values), summary[tag][key]["maximum"])
                self.assertEqual(
                    sum(value > limit for value in values), summary[tag][key]["failed"]
                )
        for row in cases:
            self.assertEqual(
                row["failures"], "numeric" if float(row["box"]) > 0.05 else ""
            )
            for cutoff in ("0.15", "0.001"):
                self.assertEqual(row["native_" + cutoff], row["exported_" + cutoff])
                self.assertFalse(row["lost_" + cutoff] or row["gained_" + cutoff])
        self.assertEqual(len(bound), 128)
        self.assertEqual(len({(row["tag"], row["image"]) for row in bound}), 128)
        for row in bound:
            case = keys[row["tag"], row["image"], "all"]
            self.assertEqual(
                (row["output"], row["count"]), (case["output"], case["exported_0.15"])
            )
        self.assertEqual(
            {row["image"] for row in locations},
            {row["image"] for row in cases if row["failures"]},
        )
        self.assertEqual(sum(int(row["anchors"]) for row in locations), 30)
        for row in locations:
            self.assertLess(
                max(float(row[key]) for key in ("native_peak", "exported_peak")), 0.001
            )

    def test_numeric_failure_still_checks_decisions(self):
        dense = np.zeros((5, 33600), np.float32)
        dense[:4, 0] = [5, 5, 3, 3]
        dense[4, 0] = 0.2
        changed = dense.copy()
        changed[0, 0] += 0.1
        stats = inspect_pair((dense, None), (changed, None))
        self.assertEqual(stats["failures"], ["numeric"])
        changed[4, 0] = 0.14
        stats = inspect_pair((dense, None), (changed, None))
        self.assertEqual(stats["failures"], ["numeric", "decision_0.15"])
        self.assertEqual(stats["decisions"]["0.15"]["lost"], [(0, 0)])
        self.assertEqual(stats["decisions"]["0.001"]["counts"], [1, 1])
        record = dict(stats, tag="yoloe", image=22, case="one", output="example")
        self.assertEqual(public_row(record)["lost_0.15"], "0/0")
        summary = summarize([record])
        self.assertEqual(summary["0.15"]["numeric_and_changed"], 1)
        self.assertEqual(summary["0.001"]["numeric_and_changed"], 0)
        self.assertEqual(summary["box"]["failed_images"], 1)
        with self.assertRaises(ValueError):
            compare((dense, None), (changed, None))

    def test_binding_and_schedule(self):
        raw = fixture()[1]
        rows = ranked_rows(raw, 5)
        verify_bound("yoloe26", raw, rows)
        with self.assertRaises(AssertionError):
            verify_bound("yoloe26", raw, rows[1:])
        order = list(schedule())
        self.assertEqual(len(set(order)), 500)
        for index in range(250):
            self.assertNotEqual(order[index][2], order[index + 250][2])
        records = [
            dict(tag=tag, image=10, case=name, failures=[])
            for tag in TAGS
            for name in CASES
        ]
        self.assertFalse(verify_records(records, [{"id": 10}]))
        records[0]["failures"].append("numeric")
        self.assertEqual(verify_records(records, [{"id": 10}])["numeric"], 1)
        with self.assertRaises(ValueError):
            verify_records(records[:-1], [{"id": 10}])

    def test_multilabel_rank_and_inverse(self):
        dense, raw = fixture()
        keys, ties = selection(dense, raw)
        self.assertEqual(ties, 2)
        self.assertIn((0, 0), keys)
        self.assertIn((0, 1), keys)
        rows = ranked_rows(raw, 5, 0.8)
        np.testing.assert_array_equal(rows[:, [0, 1]], [[0, 1], [1, 0]])
        np.testing.assert_array_equal(rows[:, 3:], [[5, 8, 8, 12]] * 2)
        compare((dense, raw), remap(*remap(dense, raw)))

    def test_boundary_and_bad_ids(self):
        dense, raw = fixture()
        swapped = raw.copy()
        swapped[0, -1, :4] = dense[:4, 299]
        stats = compare((dense, raw), (dense, swapped))
        self.assertEqual(stats["cap_swaps"], 1)
        for value in (0, 1.5, -1, 5, np.nan):
            broken = raw.copy()
            broken[0, 0, 5] = value
            with self.assertRaises(ValueError):
                selection(dense, broken)
        with self.assertRaises(ValueError):
            ranked_rows(raw[:, :299], 5)
        with self.assertRaises(ValueError):
            ranked_rows(raw[:, ::-1], 5)

    def test_ranked_dispatch(self):
        runtime = Runtime.__new__(Runtime)
        runtime.ranked, runtime.trt, runtime.active = True, False, 5
        runtime.has_mask = False
        runtime.io, runtime.session, runtime.output = Mock(), Mock(), Mock()
        runtime.output.numpy.return_value = fixture()[1]
        runtime.image = Mock()
        runtime.image.shape.return_value = (1, 3, 1280, 1280)
        with self.assertRaises(ValueError):
            runtime.bind(np.zeros((1, 5, 512), np.float32), 80)
        with patch("postprocess.nms", side_effect=AssertionError):
            rows = runtime.final(None)
        self.assertGreater(len(rows), 2)
        runtime.io.synchronize_outputs.assert_called_once()
        runtime.ranked = False
        workspace = Mock()
        workspace.select.return_value = rows
        self.assertLess(len(runtime.final(workspace)), len(rows))

    def test_static_ranked_rejected(self):
        session = Mock()
        session.get_providers.return_value = ["CUDAExecutionProvider"]
        session.get_outputs.return_value = [Mock(shape=[1, 300, 6])]
        session.get_inputs.return_value = [Mock(shape=[1, 3, 1280, 1280])]
        with patch("open_runtime.ort.InferenceSession", return_value=session):
            with self.assertRaisesRegex(ValueError, "dynamic text"):
                Runtime("static.onnx", None)


if __name__ == "__main__":
    unittest.main()
