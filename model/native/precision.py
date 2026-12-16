"""Alternate execution order. Save candidates for an independent post-NMS check."""
import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from backends import NAMES, backend, upload
from compare import gpu
from path_b import Filter
from verify import preprocess, reference


def benchmark(args, stack):
    paths = sorted(args.images.glob("*.jpg"))
    if len(paths) != 128 or args.rounds <= 0 or args.rounds % 2:
        raise ValueError("Expected COCO128 and a positive even round count")
    names = args.backends
    if len(set(names)) != len(names):
        raise ValueError("Duplicate backend")
    image = gpu(preprocess(paths[0]))
    workspace = stack.enter_context(Filter())
    models = {name: backend(name, image, stack) for name in names}
    stored = {}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample", "round", "position", "variant", "candidates", "us"])
    for step in range(-12, args.rounds * len(paths)):
        r, i = divmod(step if step >= 0 else step + 12, len(paths))
        path = paths[i]
        upload(image, np.ascontiguousarray(preprocess(path)))
        pivot = (i + r // 2) % len(names)
        order = names[pivot:] + names[:pivot]
        if r % 2:
            order = order[::-1]
        for pos, name in enumerate(order):
            model = models[name]
            if hasattr(model, "io"):
                model.io.synchronize_inputs()
            start = perf_counter_ns()
            rows = model.run(workspace)
            us = (perf_counter_ns() - start) / 1000
            if step < 0:
                np.testing.assert_array_equal(rows, reference(model.output.numpy()))
                continue
            key = name + "_" + path.stem
            if r == 0:
                if not np.isfinite(rows).all():
                    raise ValueError(key)
                stored[key] = rows.copy()
            else:
                np.testing.assert_array_equal(rows, stored[key], err_msg=key)
            writer.writerow([path.stem, r, pos, name, len(rows), round(us, 3)])
        sys.stdout.flush()
    np.savez(args.save, **stored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--backends", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--save", default="candidates.npz")
    parser.add_argument("--rounds", type=int, default=2)
    with ExitStack() as stack:
        benchmark(parser.parse_args(), stack)
