"""Exercise ties, then inspect node placement on a COCO128 raw output."""

import json

import numpy as np
from vocabulary import K
import onnxruntime as ort

from compare import gpu
from path_b import Filter, MODES, SHAPE
from verify import reference


def test_ties(workspace):
    raw = np.empty(SHAPE, np.float32)
    rng = np.random.default_rng(101)
    for count in [0, 1, 2, 31, 32, 33, 127, 128, 129, 512, 8192, 16800, 33599, 33600]:
        raw[:] = rng.uniform(-0.2, 0.14, raw.shape)
        raw[:, 4 + K :] = 0.9
        columns = rng.choice(33600, count, replace=False)
        labels = rng.integers(0, K, size=count)
        raw[0, 4 + labels, columns] = 0.15
        raw[0, 4 + (labels + 3) % K, columns] = 0.15
        value = gpu(raw)
        expected = reference(raw)
        for mode in MODES:
            np.testing.assert_array_equal(
                workspace.run(value, mode), expected, err_msg=mode
            )
        print(count, "OK")


def placement(name, tensor):
    options = ort.SessionOptions()
    options.enable_profiling = True
    model = ort.InferenceSession(
        name + ".onnx", options, providers=["CUDAExecutionProvider"]
    )
    if model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA provider unavailable")
    model.run(None, {"output0": tensor})
    with open(model.end_profiling()) as file:
        for event in json.load(file):
            args = event.get("args", {})
            if args.get("provider"):
                print(
                    name,
                    args["op_name"],
                    args["provider"],
                    args.get("output_type_shape"),
                )


if __name__ == "__main__":
    with Filter() as workspace:
        test_ties(workspace)
    x = np.fromfile("raw/000000000009.bin", np.float32).reshape(SHAPE)
    for key in ("orig", "v1", "v11"):
        placement(key, x)
