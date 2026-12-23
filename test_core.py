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

    def test_batch_reference(self):
        from batch_check import edge_batch

        for active in (1, 7):
            raw = edge_batch(active, 0.5)
            rows = [reference(image[None], active, 0.5) for image in raw]
            self.assertEqual(
                [len(result) for result in rows], [2, 0, 33600, 3, 3, 33600, 0, 2]
            )
            np.testing.assert_array_equal(rows[0][:, :2], [[1, 0], [33599, active - 1]])
            self.assertEqual(len(nms(rows[0])), 1 if active == 1 else 2)
            np.testing.assert_array_equal(nms(rows[2])[:, :2], [[0, active - 1]])
            np.testing.assert_array_equal(nms(rows[3])[:, :2], [[0, 0]])

    def test_invalid_batches(self):
        from unittest.mock import Mock
        from path_b import Filter

        workspace = Filter.__new__(Filter)
        workspace.handle = True
        value = Mock()
        value.device_name.return_value = "cuda"
        value.data_type.return_value = "tensor(float)"
        for shape, active, threshold in (
            ((0, 84, 33600), 1, 0.15),
            ((9, 84, 33600), 1, 0.15),
            ((2, 84, 33601), 1, 0.15),
            ((2, 5, 33600), 2, 0.15),
            ((2, 85, 33600), 80, 0.15),
            ((2, 84, 33600), 1, float("nan")),
            ((2, 84, 33600), 1, 1.1),
        ):
            value.shape.return_value = shape
            with self.subTest(shape=shape, active=active, threshold=threshold):
                with self.assertRaises(ValueError):
                    workspace.select_batch(value, active, threshold)
        value.data_ptr.assert_not_called()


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


class RowReadbackTests(unittest.TestCase):
    def test_payload_and_order(self):
        from rows import COUNTS, ORDERS, payload

        self.assertEqual(payload("selected", 1, 0), 672000)
        self.assertEqual(payload("selected", 80, 0), payload("contiguous", 80, 0))
        self.assertEqual(payload("mapped", 5, 32), 900)
        for k in COUNTS:
            orders = [ORDERS[(r + k) % 6] for r in range(6)]
            self.assertEqual(len(set(orders)), 6)
            for m in ORDERS[0]:
                self.assertEqual(
                    sorted(row.index(m) for row in orders), [0, 0, 1, 1, 2, 2]
                )

    def test_check_rows(self):
        from rows_summary import load
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "incomplete.csv"
            path.write_text(
                "sample,round,k,position,mode,candidates,boxes,bytes,filter_us,total_us\n"
                "a,0,1,0,selected,0,0,672000,3,50\n"
            )
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load(path, False)

    def test_published_readback_summaries(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path
        from rows_summary import summarize

        folder = Path(__file__).parent / "results" / "rows"
        for name in ("real", "density"):
            with self.subTest(name=name), redirect_stdout(io.StringIO()) as output:
                summarize(folder / f"{name}.csv", name == "density")
                expected = (folder / f"{name}-summary.csv").read_text()
                self.assertEqual(output.getvalue(), expected)
