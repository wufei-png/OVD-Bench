"""Vary only the decoder's active prefix. Never change the NC=80 model."""

import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from backends import upload
from compare import gpu
from engine import Detector
from path_b import Filter, SHAPE
from verify import preprocess, reference
from vocabulary import COCO, LABELS

COUNTS = (1, 5, 20, 40, 72, 80)


def main(stack):
    files = sorted(Path("images").glob("*.jpg"))
    if tuple(LABELS) != COCO or len(files) != 128:
        raise ValueError("Use the complete COCO80 run")
    Path("prefixes.json").write_text(
        json.dumps({k: COCO[:k] for k in COUNTS}, indent=2)
    )
    filters = {k: stack.enter_context(Filter(k)) for k in COUNTS}
    image = gpu(preprocess(files[0]))
    model = Detector(image, "DEFAULT", graph=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["case", "sample", "round", "k", "mode", "candidates", "payload", "us"]
    )

    def sweep(kind, sample, r, i, source, raw):
        shift = (i + r // 2) % len(COUNTS)
        order = COUNTS[shift:] + COUNTS[:shift]
        for k in order[::-1] if r % 2 else order:
            ref = reference(raw, k)
            modes = ("contiguous", "mapped")
            for mode in modes[::-1] if (r + i) % 2 else modes:
                start = perf_counter_ns()
                if kind == "integrated":
                    rows = model.run(filters[k], mode)
                else:
                    rows = filters[k].run(source, mode)
                us = (perf_counter_ns() - start) / 1000
                np.testing.assert_array_equal(rows, ref)
                if r >= 0:
                    writer.writerow(
                        [
                            kind,
                            sample,
                            r,
                            k,
                            mode,
                            len(rows),
                            raw.nbytes if mode == "contiguous" else 4 + 28 * len(rows),
                            round(us, 3),
                        ]
                    )
        sys.stdout.flush()

    rng = np.random.default_rng(15)
    for n in [0, 32, 512, 8192, 33600]:
        raw = np.zeros(SHAPE, np.float32)
        raw[0, 4, rng.permutation(33600)[:n]] = 0.5
        source = gpu(raw)
        for r in range(-4, 12):
            sweep("synthetic", n, r, 0, source, raw)

    for r in range(-1, 2):
        for i, path in enumerate(files[:2] if r < 0 else files):
            upload(image, np.ascontiguousarray(preprocess(path)))
            model.io.synchronize_inputs()
            model.run(filters[80])
            raw = model.output.numpy().copy()
            sweep("filter", path.stem, r, i, model.output, raw)
            sweep("integrated", path.stem, r, i, None, raw)


if __name__ == "__main__":
    with ExitStack() as stack:
        main(stack)
