"""Bounded image pipeline. Only the calling thread touches the GPU."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort

from backends import backend, NAMES, upload
from path_b import Filter
from postprocess import nms
from PIL import Image


def buffer():
    return np.empty((1, 3, 1280, 1280), dtype=np.float32)


def load_into(path, out):
    with Image.open(path) as image:
        im = image.convert("RGB")
    w, h = [round(1280 * x / max(im.size)) for x in im.size]
    x0, y0 = (1280 - w) // 2, (1280 - h) // 2
    resized = im.resize((w, h), Image.Resampling.BILINEAR)
    target = out[0]
    pad = np.float32(114) / np.float32(255)
    target[:, :y0, :] = pad
    target[:, y0+h:, :] = pad
    target[:, :, :x0] = pad
    target[:, :, x0+w:] = pad
    np.divide(np.asarray(resized).transpose(2, 0, 1), np.float32(255),
              out=target[:, y0:y0+h, x0:x0+w], dtype=np.float32)
    return out


def run(paths, image, model, workspace, workers):
    def detect(x):
        upload(image, x)
        if hasattr(model, "io"):
            model.io.synchronize_inputs()
        return model.run(workspace).copy()

    if not workers:
        slot = buffer()
        for path in paths:
            yield nms(detect(load_into(path, slot)))
        return
    with ThreadPoolExecutor(workers) as pool, ThreadPoolExecutor(1) as post:
        inputs = deque()
        outputs = deque()
        it = iter(paths)
        for _ in range(workers + 1):
            path = next(it, None)
            if path is not None:
                inputs.append(pool.submit(load_into, path, buffer()))
        while inputs:
            current = inputs.popleft().result()
            rows = detect(current)
            # Upload has completed, so this host slot can safely be refilled.
            path = next(it, None)
            if path is not None:
                inputs.append(pool.submit(load_into, path, current))
            outputs.append(post.submit(nms, rows))
            if len(outputs) >= 2:
                yield outputs.popleft().result()
        for item in outputs:
            yield item.result()


def measure(args):
    paths = sorted(args.images.glob("*.jpg"))
    if len(paths) != 128 or min(args.workers) < 0 or args.rounds < 1:
        raise ValueError("Expected 128 JPEGs, nonnegative workers and positive rounds")
    image = ort.OrtValue.ortvalue_from_shape_and_type((1, 3, 1280, 1280), np.float32, "cuda", 0)
    print("backend,round,workers,images,seconds,images_per_second,boxes", flush=True)
    for name in args.backends:
        with ExitStack() as stack:
            workspace = stack.enter_context(Filter())
            model = backend(name, image, stack)
            list(run(paths[:12], image, model, workspace, 0))
            expected = None
            for r in range(args.rounds):
                for workers in (args.workers if r % 2 == 0 else args.workers[::-1]):
                    start = perf_counter()
                    results = list(run(paths, image, model, workspace, workers))
                    duration = perf_counter() - start
                    if len(results) != len(paths):
                        raise RuntimeError("Incomplete batch")
                    if expected is None:
                        expected = results
                    for x, y in zip(results, expected):
                        np.testing.assert_array_equal(x, y)
                    print(name, r, workers, len(paths), f"{duration:.6f}",
                          f"{len(paths)/duration:.4f}", sum(map(len, results)), sep=",", flush=True)
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--backends", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument("--rounds", type=int, default=2)
    measure(parser.parse_args())
