"""Paired full, prefix and mapped readback on a single fixed 80-slot detector."""

import argparse
import csv
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from postprocess import nms
from verify import preprocess, reference

COUNTS = (1, 5, 20, 40, 80)
ORDERS = list(permutations(("selected", "mapped", "contiguous")))
DENSITIES = (0, 32, 128, 256, 512, 1024, 2048, 4096, 8192, 16800, 33600)


def payload(mode, k, count):
    if mode == "mapped":
        return 4 + 28 * count
    return (4 + k if mode == "selected" else 84) * 33600 * 4


def sweep(writer, filters, raw, source, sample, trial, offset, model=None):
    pivot = (offset + trial) % len(COUNTS)
    keys = COUNTS[pivot:] + COUNTS[:pivot]
    for k in keys[::-1] if trial % 2 else keys:
        expected = reference(raw, k)
        if model:
            final = nms(expected)
        for pos, mode in enumerate(ORDERS[(offset + trial + k) % len(ORDERS)]):
            start = perf_counter_ns()
            if model:
                model.session.run_with_iobinding(model.io)
                model.io.synchronize_outputs()
            ready = perf_counter_ns()
            rows = filters[k].run(source, mode)
            filtered = perf_counter_ns()
            if model:
                boxes = nms(rows, 0.45)
            end = perf_counter_ns()
            np.testing.assert_array_equal(rows, expected)
            if model:
                np.testing.assert_array_equal(boxes, final)
            if trial >= 0:
                writer.writerow(
                    [
                        sample,
                        trial,
                        k,
                        pos,
                        mode,
                        len(rows),
                        len(boxes) if model else "",
                        payload(mode, k, len(rows)),
                        (filtered - ready) / 1000,
                        (end - start) / 1000 if model else "",
                    ]
                )


def main(args, stack):
    from path_b import Filter, SHAPE
    from engine import Detector
    from compare import gpu
    from backends import upload

    filters = {k: stack.enter_context(Filter(k)) for k in COUNTS}
    with args.out.open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            "sample round k position mode candidates boxes bytes filter_us total_us".split()
        )
        if args.synthetic:
            rng = np.random.default_rng(15)
            for i, n in enumerate(DENSITIES):
                raw = np.zeros(SHAPE, np.float32)
                raw[0, 4, rng.permutation(33600)[:n]] = 0.5
                value = gpu(raw)
                for r in range(-4, 18):
                    sweep(writer, filters, raw, value, n, r, i)
                file.flush()
            return
        files = sorted(args.images.glob("*.jpg"))
        if len(files) != 128:
            raise ValueError("Expected 128 images")
        image = gpu(preprocess(files[0]))
        model = Detector(image, "HEURISTIC", graph=True)
        for step in range(-2, len(files) * len(ORDERS)):
            r, i = divmod(step, len(files))
            path = files[i]
            upload(image, np.ascontiguousarray(preprocess(path)))
            model.io.synchronize_inputs()
            # Separate untimed inference supplies the NumPy reference.
            model.run(filters[80])
            raw = model.output.numpy().copy()
            sweep(writer, filters, raw, model.output, path.stem, r, i, model)
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--out", type=Path, required=True)
    with ExitStack() as stack:
        main(parser.parse_args(), stack)
