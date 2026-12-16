"""Compare fixed-address CUDA sessions against DEFAULT on identical inputs."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from compare import gpu
from engine import Detector
from path_b import Filter
from verify import preprocess


def compare(rows, ref):
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite candidate")
    if not np.array_equal(rows[:, :2], ref[:, :2]):
        return 0, 0, "", ""
    delta = np.abs(rows - ref)
    return (1, int(np.array_equal(rows, ref)),
            float(delta[:, 2].max(initial=0)), float(delta[:, 3:].max(initial=0)))


def run(args, workspace):
    files = sorted(args.images.glob("*.jpg"))
    if len(files) != 128 or args.rounds <= 0 or args.rounds % 2 or args.warmup < 1:
        raise ValueError("Expected 128 JPEGs, positive even rounds and positive warmup")
    image = gpu(preprocess(files[0]))
    names = args.variants.split(",")
    if "default" not in names or len(names) != len(set(names)):
        raise ValueError("Include default and use unique variants")
    models = {}
    for name in names:
        method = name.removesuffix("_graph").upper()
        if method not in ("DEFAULT", "HEURISTIC"):
            raise ValueError(name)
        models[name] = Detector(image, method, name.endswith("_graph"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample", "round", "position", "variant", "candidates", "us",
                     "same_ids", "exact", "max_score_delta", "max_coord_delta"])
    for step in range(-args.warmup, args.rounds * len(files)):
        r, i = divmod(step if step >= 0 else step + args.warmup, len(files))
        image.update_inplace(np.ascontiguousarray(preprocess(files[i])))
        pivot = (i + r // 2) % len(names)
        order = names[pivot:] + names[:pivot]
        if r % 2:
            order.reverse()
        results = {}
        for name in order:
            model = models[name]
            model.io.synchronize_inputs()
            start = perf_counter_ns()
            rows = model.run(workspace)
            us = (perf_counter_ns() - start) / 1000
            results[name] = (rows.copy(), us)
        if step >= 0:
            for position, name in enumerate(order):
                rows, us = results[name]
                writer.writerow([files[i].stem, r, position, name, len(rows), round(us, 3),
                                 *compare(rows, results["default"][0])])
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="default,heuristic,default_graph,heuristic_graph")
    parser.add_argument("--images", type=Path, default=Path("images"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=12)
    with Filter() as workspace:
        run(parser.parse_args(), workspace)
