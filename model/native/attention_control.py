"""Check graph instrumentation and inspect NMS decisions on COCO image 42."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from attention import BLOCKS, CASES, inputs, instrument
from postprocess import nms
from verify import preprocess, reference


def inspect(images, threads):
    model = onnx.load("world.onnx")
    bias = {
        t.name: onnx.numpy_helper.to_array(t)
        for t in model.graph.initializer
        if t.name.endswith(".gl.bias")
    }
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads

    def session(graph):
        return ort.InferenceSession(graph, opt, providers=["CPUExecutionProvider"])

    original = session("world.onnx")
    probe = session(instrument(model))
    text = np.load("world.npy")
    image = np.ascontiguousarray(preprocess(images / "000000000042.jpg"))
    result = {}
    exact_gate = repeat = None
    for name in CASES:
        feed = inputs(text, name)
        raw, *trace = probe.run(None, dict(images=image, **feed))
        if name in ("exact", "zero", "repeat"):
            plain = original.run(None, dict(images=image, text=feed["text"]))[0]
            np.testing.assert_array_equal(raw, plain)
        if name == "zero":
            for j, i in enumerate(BLOCKS):
                projected, scores, gate, features = trace[4 * j : 4 * j + 4]
                expected = bias[f"net.model.{i}.attn.gl.bias"]
                np.testing.assert_array_equal(
                    projected[0, 1:], np.broadcast_to(expected, projected[0, 1:].shape)
                )
                assert np.all(scores[..., 1:] == scores[..., 1:2])
                if j == 0:
                    wins = scores[..., 1] > scores[..., 0]
                    assert wins.any()
                    changed = gate > exact_gate
                    result["first_block"] = dict(
                        strict_wins=int(wins.sum()),
                        gate_increases=int(changed.sum()),
                        increases_on_wins=int((wins & changed).sum()),
                        max_gate_delta=float(abs(gate - exact_gate).max()),
                    )
        if name == "exact":
            exact_gate = trace[2].copy()
            raw = np.pad(raw, ((0, 0), (0, 79), (0, 0)))
        if name == "repeat":
            repeat = raw[:, :5].copy()
        if name == "mask_all":
            np.testing.assert_array_equal(repeat, raw[:, :5])
        rows = reference(raw, 1)
        result[name] = dict(before=len(rows), kept=nms(rows).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("../80/images"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(inspect(args.images, args.threads), indent=2))
