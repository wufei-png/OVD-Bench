"""Compare FP32 image batching to independent dynamic-vocabulary calls on CPU."""

import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort

from verify import preprocess


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(name, options, providers=["CPUExecutionProvider"])


def check(model, paths, writer):
    dynamic = session(model + ".onnx")
    batched = session(model + "-batch.onnx")
    text = np.load(model + ".npy")
    for start in range(0, len(paths), 8):
        group = paths[start : start + 8]
        images = np.ascontiguousarray(
            np.concatenate([preprocess(path) for path in group])
        )
        expected = np.concatenate(
            [
                dynamic.run(None, {"images": image[None], "text": text})[0]
                for image in images
            ]
        )
        if expected.shape != (8, 84, 33600) or not np.isfinite(expected).all():
            raise ValueError("Invalid reference output")
        for size in (1, 2, 4, 8):
            for offset in range(0, 8, size):
                batch = slice(offset, offset + size)
                actual = batched.run(None, {"images": images[batch], "text": text})[0]
                np.testing.assert_allclose(
                    actual, expected[batch], rtol=1e-5, atol=1e-5
                )
                delta = np.abs(actual - expected[batch])
                writer.writerow(
                    [
                        model,
                        size,
                        group[offset].stem,
                        delta[:, :4].max(),
                        delta[:, 4:].max(),
                    ]
                )
        print(model, start + 8, flush=True)


if __name__ == "__main__":
    files = sorted(Path("../80/images").glob("*.jpg"))
    if len(files) != 128:
        raise ValueError("Expected COCO128")
    with open("batch-export.csv", "w") as file:
        output = csv.writer(file, lineterminator="\n")
        output.writerow(
            ["model", "batch", "first_image", "max_box_delta", "max_score_delta"]
        )
        for tag in ("world", "yoloe"):
            check(tag, files, output)
