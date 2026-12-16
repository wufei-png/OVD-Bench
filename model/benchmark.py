"""Time paired ONNX runs from a device input to ordered CPU output."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from verify import preprocess, reference, session


def sample(path, images):
    if images:
        return np.ascontiguousarray(preprocess(path)), None
    raw = np.fromfile(path, np.float32).reshape(1, 84, 33600)
    return raw, reference(raw)


def measure(model, value):
    io = model.io_binding()
    io.bind_ortvalue_input(model.get_inputs()[0].name, value)
    io.bind_output("candidates", "cpu")
    io.synchronize_inputs()
    start = perf_counter_ns()
    model.run_with_iobinding(io)
    io.synchronize_outputs()
    elapsed = (perf_counter_ns() - start) / 1000
    return elapsed, io.get_outputs()[0].numpy().copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--cpu", action="store_true", help="use the CPU provider and host input")
    parser.add_argument("--images", action="store_true", help="compare two compact detectors")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=32)
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 2 or args.warmup < 0:
        parser.error("Use positive even rounds and nonnegative warmup")
    models = [session(p, not args.cpu) for p in (args.baseline, args.candidate)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample", "round", "order", "candidates", "a_us", "b_us"])
    total = len(args.inputs)
    for step in range(-args.warmup, args.rounds * total):
        r, i = divmod(step if step >= 0 else step + args.warmup, total)
        path = args.inputs[i]
        host, expected = sample(path, args.images)
        value = ort.OrtValue.ortvalue_from_numpy(host, "cpu" if args.cpu else "cuda", 0)
        order = "AB" if (i + r) % 2 == 0 else "BA"
        timings = {}
        for key in order:
            elapsed, result = measure(models["AB".index(key)], value)
            timings[key] = round(elapsed, 3)
            if expected is None:
                expected = result
            else:
                np.testing.assert_array_equal(result, expected, err_msg=str(path))
        if step >= 0:
            writer.writerow([path.name, r, order, len(expected), timings["A"], timings["B"]])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
