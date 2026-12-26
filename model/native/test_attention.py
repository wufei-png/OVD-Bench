"""CPU checks for the attention experiment. Requires the ONNX package."""

import unittest

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper

from attention import BLOCKS, inputs
from attention_boxes import match
from mask_export import SUBSETS, add_mask, block_masks


class AttentionTests(unittest.TestCase):
    def graph(self):
        def tensor(name, shape):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

        nodes = []
        for block in BLOCKS:
            base = f"/model.{block}/attn/"
            nodes.append(
                helper.make_node(
                    "Einsum",
                    ["scores"],
                    [base + "logits"],
                    equation="abcde->abcde",
                    name=base + "Einsum",
                )
            )
            nodes.append(
                helper.make_node(
                    "ReduceMax",
                    [base + "logits"],
                    [str(block)],
                    axes=[-1],
                    name=base + "ReduceMax",
                )
            )
        graph = helper.make_graph(
            nodes,
            "attention",
            [tensor("text", [1, "classes", 512]), tensor("scores", [1, 1, 1, 1, 80])],
            [tensor(str(block), [1] * 5) for block in BLOCKS],
        )
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )

    def test_shared_mask(self):
        net = ort.InferenceSession(
            add_mask(self.graph()).SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        self.assertEqual(net.get_inputs()[0].shape, [1, 80, 512])
        scores = np.arange(-80, 0, dtype=np.float32).reshape(1, 1, 1, 1, 80)
        for count in (1, 5, 80):
            feed = dict(
                text=np.zeros((1, 80, 512), np.float32),
                scores=scores,
                keep=scores < count - 80,
            )
            maxima = net.run(None, feed)
            self.assertEqual([value.item() for value in maxima], [count - 81] * 4)

    def test_independent_masks(self):
        net = ort.InferenceSession(
            add_mask(self.graph(), independent=True).SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        self.assertEqual(
            [value.name for value in net.get_inputs()[2:]],
            ["keep_12", "keep_15", "keep_18", "keep_21"],
        )
        scores = np.arange(-80, 0, dtype=np.float32).reshape(1, 1, 1, 1, 80)
        self.assertEqual(set(SUBSETS), {format(value, "04b") for value in range(16)})
        for count in (1, 5, 80):
            for subset in SUBSETS:
                feed = block_masks(count, subset)
                for block, bit in zip(BLOCKS, subset, strict=True):
                    np.testing.assert_array_equal(
                        feed[f"keep_{block}"].ravel(),
                        (np.arange(80) < count) | (bit == "1"),
                    )
                maxima = net.run(
                    None,
                    dict(
                        text=np.zeros((1, 80, 512), np.float32), scores=scores, **feed
                    ),
                )
                self.assertEqual(
                    [value.item() for value in maxima],
                    [-1 if bit == "1" else count - 81 for bit in subset],
                )

    def test_invalid_controls(self):
        for count, subset in ((0, "1111"), (81, "0000"), (5, "010"), (1, "1002")):
            with self.assertRaises(ValueError):
                block_masks(count, subset)
        for change in ("name", "axis", "input"):
            model = self.graph()
            reduction = model.graph.node[1]
            if change == "name":
                reduction.name = "/model.13/attn/ReduceMax"
            elif change == "axis":
                reduction.attribute[0].ints[0] = 1
            else:
                reduction.input[0] = "scores"
            with self.assertRaises(ValueError):
                add_mask(model, independent=True)

    def test_interventions(self):
        text = np.ones((1, 80, 512), np.float32)
        self.assertEqual(inputs(text, "exact")["text"].shape, (1, 1, 512))
        np.testing.assert_array_equal(inputs(text, "repeat")["text"], text)
        for case, targets in (
            ("mask_18", [18]),
            ("zero", []),
            ("mask_all", BLOCKS),
            ("zero_logits", BLOCKS),
        ):
            feed = inputs(text, case)
            self.assertEqual(feed["fill"].shape, ())
            self.assertEqual(feed["fill"], 0 if case == "zero_logits" else -np.inf)
            np.testing.assert_array_equal(feed["text"][:, 0], text[:, 0])
            self.assertFalse(feed["text"][:, 1:].any())
            for i in BLOCKS:
                mask = feed[f"drop_{i}"]
                self.assertFalse(mask[0])
                self.assertEqual(mask.sum(), 79 if i in targets else 0)

    def test_match(self):
        row = np.array([[0, 0, 0.6, 10, 10, 3, 4]], np.float32)
        self.assertEqual(match(row, row[:0]), [])
        self.assertEqual(match(row[:0], row), [])
        self.assertEqual(match(row, np.repeat(row, 2, axis=0)), [1])
        other = row.copy()
        other[0, 1] = 1
        self.assertEqual(match(row, other), [])
        other[0, 1] = 0
        other[0, 3] += 1
        self.assertEqual(match(row, other), [0.5])
        other[0, 3] += 1
        self.assertEqual(match(row, other), [])
