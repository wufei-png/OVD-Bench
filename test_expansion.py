"""Counterexamples for sealed competition replay, endpoint order and paired inference."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from expansion import FLOOR, decode, evaluate
from expansion_collect import feed, inspect_layers, verify_seal
from expansion_competition import reach
from expansion_inputs import status
from expansion_report import verify_decoder
from expansion_stats import blocks, counts, metrics, summarize
from paired import digest


def sample(n):
    planes = np.zeros((11, n), np.float32)
    targets = []
    for i in range(n):
        planes[:4, i] = [100 + 200 * i, 100, 100, 100]
        planes[4, i] = 0.8
        targets.append(
            dict(
                id=i + 1,
                category=1,
                box=[50 + 200 * i, 50, 150 + 200 * i, 150],
                difficult=0,
            )
        )
    return planes, dict(id="000001", gt=targets, width=1280, height=1280)


class Expansion(unittest.TestCase):
    def test_pre_argmax_ties_floor_and_freed_suppressor(self):
        planes, item = sample(3)
        planes[:4, 1] = planes[:4, 0]
        planes[4] = [0.8, 0.7, FLOOR]
        planes[10] = [0.9, 0.7, FLOOR]
        result = evaluate(planes, item, 0)
        old, new = [result["cells"][c] for c in ("00", "01")]
        self.assertEqual(old["parent"], {"1": 0})
        self.assertEqual(old["old"]["50"]["hits"], {"1": 0, "2": -1, "3": 2})
        self.assertEqual(new["old"]["50"]["hits"], {"1": 1, "2": -1, "3": 2})
        self.assertEqual(result["forecast"]["50"], {"1": 0, "3": 0})
        self.assertEqual(new["new"]["50"]["fp"], 1)
        # Filtering 01 after argmax loses the original .8 runner-up at location 0.
        self.assertEqual(new["restored"][0]["category_id"], 7)
        self.assertEqual(old["restored"][0]["category_id"], 1)
        impact = reach(planes, old, new, item["gt"])
        self.assertEqual(impact["events"], "0:1:hit:hit")
        self.assertEqual(impact["ties"], 2)
        self.assertEqual(impact["stolen_hits_50"], 1)
        self.assertEqual(impact["released"], 1)
        self.assertEqual(impact["direct_loss_50"], 0)
        self.assertEqual(impact["switched_50"], 1)
        verify_decoder(planes, item, 1)

    def test_uncontested_hit_can_be_lost_to_a_released_suppressor(self):
        planes, item = sample(3)
        # A suppresses B, B overlaps C at .481, A and C survive together.
        planes[0] = [100, 135, 170]
        planes[4] = [0.9, 0.8, 0.7]
        planes[10, 0] = 0.95
        item["gt"] = [dict(id=1, category=1, box=[120, 50, 220, 150], difficult=0)]
        result = evaluate(planes, item, 0)
        self.assertEqual(result["cells"]["00"]["parent"], {"1": 0})
        self.assertEqual(result["cells"]["00"]["old"]["50"]["hits"], {"1": 2})
        self.assertEqual(result["cells"]["01"]["parent"], {"2": 1})
        self.assertEqual(result["forecast"]["50"], {"1": 1})
        impact = reach(planes, result["cells"]["00"], result["cells"]["01"], item["gt"])
        self.assertEqual(impact["stolen_hits_50"], 0)
        self.assertEqual(impact["blocked_loss_50"], 1)
        self.assertEqual(impact["parent_changes"], 2)

    def test_cancellation_and_interaction(self):
        planes, item = sample(3)
        planes[10, 0] = 0.9
        before = evaluate(planes, item, 0)
        changed = planes.copy()
        changed[10, 0] = 0.1
        changed[0, 1] += 90
        after = evaluate(changed, item, 1)
        cells = {**before["cells"], **after["cells"]}
        row = counts(cells, before["forecast"], "50")
        values = metrics({k: np.array([v]) for k, v in row.items()})
        for k, v in dict(
            TP=0,
            FP=1,
            FN=1,
            TN=1,
            precision=0,
            recall=0,
            disagreement=2 / 3,
            fusion_C1=0,
            fusion_C0=1 / 3,
            interaction=-1 / 3,
            discordant_images=1,
            pattern_100=1,
            pattern_011=1,
        ).items():
            self.assertAlmostEqual(values[k][0], v, k)
        before["forecast"]["50"]["1"] = 0
        with self.assertRaisesRegex(ValueError, "forecast drift"):
            counts(cells, before["forecast"], "50")

    def test_zero_denominators_and_image_pairs(self):
        def one(a, b):
            base, item = sample(2)
            base[10] = a
            before = evaluate(base, item, 0)
            base[10] = b
            after = evaluate(base, item, 1)
            return counts(
                {**before["cells"], **after["cells"]}, before["forecast"], "50"
            )

        draws = np.array([[1, 1], [0, 2], [2, 0], [1, 1]], float)
        stats = summarize([one(0.9, 0.9), one(0.1, 0.1)], draws)
        self.assertEqual(stats["precision"]["valid"], 2)
        self.assertEqual(stats["recall"]["valid"], 2)
        self.assertEqual(stats["disagreement"]["valid"], 3)
        self.assertEqual(stats["person_recall_11"]["valid"], 0)
        self.assertEqual(stats["precision"]["value"], 1)
        sparse = summarize([one(0.1, 0.9), one(0.1, 0.1)], draws)
        self.assertIsNone(sparse["precision"]["value"])
        self.assertEqual(sparse["recall"]["value"], 0)
        self.assertIsNone(blocks([(12, 12), (12, 12)], draws)["balanced"]["value"])
        base, item = sample(1)
        base[4] = np.nextafter(FLOOR, np.float32(0))
        before = evaluate(base, item, 0)
        after = evaluate(base, item, 1)
        row = counts({**before["cells"], **after["cells"]}, before["forecast"], "50")
        summary = summarize([row], np.ones((3, 1)))
        self.assertIsNone(summary["disagreement"]["value"])
        self.assertIsNone(summary["interaction"]["value"])

    def test_difficult_only_is_not_absence(self):
        planes, item = sample(2)
        gt = item["gt"][0]
        gt.update(category=7, difficult=1)
        item["gt"] = [gt]
        planes[10] = 0.9
        self.assertEqual(status([]), "absent")
        self.assertEqual(status([gt]), "difficult_only")
        self.assertEqual(status([gt, dict(gt, difficult=0)]), "eligible")
        result = decode(planes, item, 1)
        self.assertEqual(result["new"]["50"], dict(hits={}, fp=1))
        verify_decoder(planes, item, 1)

    def test_endpoint_is_not_minimizer_or_last_slot(self):
        def taps(fusion):
            data = [np.ones((1,), np.float32) for _ in range(24)]
            for i, p in enumerate((2, 1, 4, 0)):
                scores = np.array([-1, 1] * 3 + [p] + [99] * 73, np.float32).reshape(
                    1, 1, 1, 1, 80
                )
                data[i * 4] = scores
                data[i * 4 + 1] = scores[..., : 6 + fusion].max(-1)
            return data

        plan = inspect_layers(taps(0), None)
        self.assertEqual(plan["ray"], dict(t=0.25, sites=[[18, 0, 0, 0]]))
        self.assertEqual(plan["first"]["block"], 12)
        observed = taps(1)
        self.assertEqual(inspect_layers(observed, plan)["first"], plan["first"])
        observed[16][0] += 1
        with self.assertRaisesRegex(ValueError, "upstream drift"):
            inspect_layers(observed, plan)
        bank = np.ones((7, 512), np.float32)
        left, right = [feed(None, bank, f) for f in (0, 1)]
        self.assertEqual(left["text"].tobytes(), right["text"].tobytes())
        self.assertEqual(np.flatnonzero(left["keep"] != right["keep"]).tolist(), [6])

    def test_bad_receipt_and_seal_drift(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path)
            forecast = out / "forecast.jsonl"
            forecast.write_text("one")
            seal = digest(forecast)
            (out / "receipt").write_text("different")
            with self.assertRaisesRegex(ValueError, "receipt"):
                verify_seal(out, seal, False)
            (out / "receipt").write_text(seal)
            verify_seal(out, seal, False)
            forecast.write_text("two")
            with self.assertRaisesRegex(ValueError, "seal drift"):
                verify_seal(out, seal, False)
