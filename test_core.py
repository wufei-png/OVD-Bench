import unittest
import numpy as np
from model.vocabulary import COCO, select
from model.native.postprocess import nms
from model.verify import reference


class Tests(unittest.TestCase):
    def test_lists(self):
        self.assertEqual(len(set(COCO)), 80)
        self.assertEqual(select("toothbrush,person"), (79, 0))
        for bad in ("0", "81", "dog,dog", "unknown", ""):
            with self.assertRaises(ValueError):
                select(bad)

    def test_prefix(self):
        x = np.zeros((1, 84, 33600), np.float32)
        for k in (1, 5, 20, 40, 72, 80):
            x.fill(0)
            x[0, 3 + k, -1] = 0.15
            x[0, 4 + k :] = 1
            y = reference(x, k)
            self.assertEqual(y.shape, (1, 7))
            self.assertEqual(y[0, 1], k - 1)
            x[0, 4, -1] = 0.15
            self.assertEqual(reference(x, k)[0, 1], 0)

    def test_nms(self):
        rows = np.array(
            [[1, 0, 0.7, 5, 5, 8, 8], [2, 0, 0.7, 5, 5, 8, 8], [3, 1, 0.5, 5, 5, 8, 8]],
            np.float32,
        )
        np.testing.assert_array_equal(nms(rows), rows[[0, 2]])
        self.assertEqual(nms(rows[:0]).shape, (0, 7))


class Rendering(unittest.TestCase):
    def test_letterbox(self):
        from PIL import Image
        import matplotlib.pyplot as plt
        from model.native.render import annotate

        fig, ax = plt.subplots()
        boxes = np.array([[3, 0, 0.9, 640, 640, 1280, 640]], np.float32)
        results = annotate(fig, ax, Image.new("RGB", (640, 320)), boxes, "test")
        self.assertEqual(results[0]["xyxy"], [0, 0, 640, 320])
        plt.close(fig)


class VocabularyTests(unittest.TestCase):
    def test_order_and_single_miss(self):
        import tempfile
        from pathlib import Path
        from prompts import Vocabulary

        class Fake(Vocabulary):
            def encode(self, names):
                return np.array([[len(s)] * 512 for s in names], dtype=np.float32)

        with tempfile.TemporaryDirectory() as root:
            from unittest.mock import patch
            import os

            with patch.dict(os.environ):
                cwd = Path.cwd()
                self.addCleanup(os.chdir, cwd)
                os.chdir(root)
                encoder = Fake("yoloe")
                a = encoder.features(["a", "longer"])
                np.testing.assert_array_equal(
                    encoder.features(["longer", "a"]), a[:, ::-1]
                )
                self.assertEqual(encoder.encoded, 2)
                encoder.features(["a", "new"])
                self.assertEqual(encoder.encoded, 3)
                warm = Fake("yoloe")
                warm.features(["new", "a"])
                self.assertEqual(warm.encoded, 0)
                world = Fake("world")
                world.features(["a"])
                self.assertEqual(world.encoded, 1)
                os.chdir(cwd)

    def test_prompt_validation(self):
        from prompts import validate

        for values in ([], [" "], ["dog", " dog "], list(map(str, range(81)))):
            with self.assertRaises(ValueError):
                validate(values)
        self.assertEqual(len(validate(list(map(str, range(80))))), 80)
