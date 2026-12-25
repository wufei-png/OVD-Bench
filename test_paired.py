"""CPU release fixtures for the paired val2017 experiment."""

import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from paired import (
    LOCATIONS,
    SCORES,
    SETTINGS,
    checked,
    digest,
    replay,
    save_shard,
    shards,
    verify_shard,
    winners,
    write_json,
)
from postprocess import nms
from val_score import Pool, restored, suppress
from val_stats import ratios, resample_ap, weights


def fixture(sequence):
    truth = COCO()
    annotations, predictions = [], []
    for image, original in enumerate(sequence, 1):
        if original == 1:
            for offset in (0, 20, 40):
                annotations.append(
                    dict(
                        id=len(annotations) + 1,
                        image_id=image,
                        category_id=1,
                        bbox=[offset, 0, 12, 10],
                        area=120,
                        iscrowd=int(offset == 40),
                    )
                )
        for pos, offset in enumerate({1: [90, 0, 40, 20], 2: [90], 3: []}[original]):
            predictions.append(
                dict(
                    image_id=image,
                    category_id=1,
                    bbox=[offset, 0, 12, 10],
                    score=0.5,
                    location=pos,
                )
            )
    truth.dataset = dict(
        info={},
        images=[dict(id=index + 1) for index in range(len(sequence))],
        categories=[dict(id=1), dict(id=13)],
        annotations=annotations,
    )
    truth.createIndex()
    return truth, predictions


class Paired(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(SETTINGS), 50)
        self.assertEqual(
            sum(5000 // setting.batch for setting in SETTINGS.values()), 222500
        )
        with self.assertRaises(ValueError):
            list(shards([1, 2, 3]))

    def test_dense(self):
        raw = np.zeros((7, LOCATIONS), np.float32)
        raw[6] = 1
        dense, labels = winners(raw, 2)
        self.assertFalse(len(replay(dense, labels)))
        self.assertEqual(len(replay(dense, labels, 0)), LOCATIONS)
        for cutoff in np.float32([*SCORES, 0.001, 0.0001]):
            raw[4:6, :3] = [
                np.nextafter(cutoff, np.float32(0)),
                cutoff,
                np.nextafter(cutoff, np.float32(1)),
            ]
            dense, labels = winners(raw, 2)
            np.testing.assert_equal(
                replay(dense, labels, cutoff)[:, :2], [[1, 0], [2, 0]]
            )
        raw[5, 1] = 1
        self.assertEqual(winners(raw, 2)[1][1], 1)

    def test_boundary(self):
        for shift, expected in ((10, 1), (11, 2), (12, 2)):
            rows = np.array(
                [
                    [0, 0, 0.5, 20, 20, 29, 10],
                    [1, 0, 0.5, 20 + shift, 20, 29, 10],
                    [2, 1, 0.5, 20, 20, 29, 10],
                ],
                np.float32,
            )
            selected, parent = suppress(rows)
            np.testing.assert_equal(selected, nms(rows))
            self.assertEqual(len(selected), expected + 1)
            self.assertEqual(parent[1], 0 if shift == 10 else -1)
        boxes = restored(rows, dict(width=1280, height=1279, id=12), [1, 13])
        self.assertEqual(boxes[-1]["category_id"], 13)
        rows[:, 3:5] = 0
        self.assertFalse(restored(rows, dict(width=641, height=300, id=1), [1, 13]))

    def test_damage(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            path = run / "case.npz"
            items = [dict(id=7)]
            rows = np.empty((0, 7), np.float32)
            record = (
                *winners(np.zeros((5, LOCATIONS), np.float32), 1),
                rows,
                rows,
                "sha",
            )
            with self.assertRaises(ValueError):
                save_shard(path, [7, 7], [record] * 2)
            save_shard(path, [7], [record])
            with self.assertRaises(ValueError):
                list(checked(path, [dict(id=8)]))
            write_json(run / "identity.json", {})
            write_json(
                run / "seal.json",
                dict(
                    identity=digest(run / "identity.json"),
                    ids=[7],
                    hashes={path.name: digest(path)},
                ),
            )
            verify_shard(run, run, items, [path.name])
            for damage in (b"wrong", b"", None):
                if damage is None:
                    path.unlink()
                else:
                    path.write_bytes(damage)
                with self.assertRaises(ValueError):
                    verify_shard(run, run, items, [path.name])

    def test_empty_and_limits(self):
        with redirect_stdout(None):
            truth, rows = fixture([1, 2, 3])
            for ids, expected in (([1, 2, 3], 0), ([2, 3], None)):
                pool = Pool(truth, ids, [1])
                pool.add(ids, [])
                self.assertEqual(pool.finish()["ap"], expected)
                self.assertEqual(sum(map(sum, pool.false.values())), 0)
                with self.assertRaises(ValueError):
                    pool.add(ids, [])
            for limit in (99, 100):
                pool = Pool(truth, [1], [1])
                pool.add([1], [rows[0].copy() for _ in range(limit)] + [rows[1].copy()])
                self.assertEqual(pool.ledger[1, 1, 1][0] >= 0, limit == 99)
            for width, result in ((6, [1, -1]), (9, [1, 1])):
                pool = Pool(truth, [1], [1])
                pool.add([1], [dict(rows[1], bbox=[0, 0, width, 10])])
                self.assertEqual(pool.ledger[1, 1, 1], result)
            data = np.array([[0, 1, 1, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0]])
            result = ratios(data, 1, weights(2, 1, 10, 11601))
            self.assertEqual(
                (result["N"], result["net"], result["both_images"]), (4, 0, 1)
            )

    def test_cloned_draws(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(None):
            truth, rows = fixture([1, 2, 3])
            pool = Pool(truth, [1, 2, 3], [1, 13])
            pool.add([3], [])
            pool.add([1, 2], rows)
            self.assertEqual(pool.false[1, 1], [1, 1])
            self.assertEqual(pool.false[2, 1], [1, 1])
            pooled = pool.finish()
            path = Path(folder) / "records.npz"
            pool.save(path, True)
            draws = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2]])
            with np.load(path) as source:
                values, support = resample_ap(source, [1, 2, 3], 1, draws)
            np.testing.assert_equal(support, [1, 1, 0])
            self.assertTrue(np.isnan(values[-1]))
            self.assertAlmostEqual(pooled["ap"], values[0])
            for draw, value in zip(draws[:2], values[:2]):
                cloned, predictions = fixture(np.repeat([1, 2, 3], draw))
                metric = COCOeval(cloned, cloned.loadRes(predictions), "bbox")
                metric.evaluate()
                metric.accumulate()
                metric.summarize()
                self.assertAlmostEqual(metric.stats[0] * 100, value)


if __name__ == "__main__":
    unittest.main()
