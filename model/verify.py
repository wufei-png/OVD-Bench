"""Compare candidate records with a NumPy reference for raw tensors or images."""

import argparse
from pathlib import Path

import numpy as np
from vocabulary import K
import onnxruntime as ort


def session(path, cuda):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    ep = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    providers = [(ep, {"cudnn_conv_algo_search": "DEFAULT"})] if cuda else [ep]
    s = ort.InferenceSession(str(path), options, providers=providers)
    if s.get_providers()[0] != ep:
        raise RuntimeError(f"Cannot activate {ep}")
    return s


def reference(raw, active=K, threshold=0.15):
    if raw.shape != (1, 84, 33600) or not np.isfinite(raw).all():
        raise ValueError("Expected finite FP32 [1,84,33600]")
    if not 1 <= active <= 80 or not 0 <= threshold <= 1:
        raise ValueError("Invalid vocabulary size or score threshold")
    scores = raw[0, 4 : 4 + active]
    label = scores.argmax(axis=0)
    score = scores.max(axis=0)
    idx = np.flatnonzero(score >= np.float32(threshold))
    return np.column_stack((idx, label[idx], score[idx], raw[0, :4][:, idx].T)).astype(
        np.float32
    )


def preprocess(path):
    from PIL import Image

    with Image.open(path) as image:
        im = image.convert("RGB")
    w, h = [round(1280 * x / max(im.size)) for x in im.size]
    canvas = Image.new("RGB", (1280, 1280), (114,) * 3)
    canvas.paste(
        im.resize((w, h), Image.Resampling.BILINEAR), ((1280 - w) // 2, (1280 - h) // 2)
    )
    return np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255


def cases(paths):
    raw = np.zeros((1, 84, 33600), np.float32)
    yield "empty", raw
    raw[0, 4 + K :] = 1
    raw[0, 4, 0] = np.nextafter(np.float32(0.15), np.float32(0))
    raw[0, [4, 3 + K], 1] = 0.15
    raw[0, 3 + K, -1] = np.nextafter(np.float32(0.15), np.float32(1))
    yield "thresholds", raw
    raw[0, 4] = 1
    yield "full", raw
    for path in paths:
        yield path.name, np.fromfile(path, np.float32).reshape(1, 84, 33600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument(
        "--raw-model", type=Path, help="compare detectors on images instead"
    )
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    model = session(args.model, args.cuda)
    if args.raw_model:
        if not args.inputs:
            parser.error("Supply at least one image")
        raw_model = session(args.raw_model, args.cuda)
        for path in args.inputs:
            feed = {"images": preprocess(path)}
            expected = reference(raw_model.run(["output0"], feed)[0])
            actual = model.run(["candidates"], feed)[0]
            np.testing.assert_array_equal(actual, expected)
            print(path.name, len(actual), "OK", flush=True)
    else:
        for name, raw in cases(args.inputs):
            actual = model.run(["candidates"], {"output0": raw})[0]
            np.testing.assert_array_equal(actual, reference(raw))
            print(name, len(actual), "OK", flush=True)
