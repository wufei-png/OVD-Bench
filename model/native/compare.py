"""Rotate variants over the same inputs, then reverse each order."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from path_b import Filter, MODES, SHAPE
from verify import cases, preprocess, reference, session


def gpu(x):
    return ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(x), "cuda", 0)


def bindings(models, value, output, full):
    result = {}
    for name, model in models.items():
        io = model.io_binding()
        io.bind_ortvalue_input("images" if full else "output0", value)
        if name == "raw":
            io.bind_ortvalue_output("output0", output)
        else:
            io.bind_output("candidates", "cpu")
        io.synchronize_inputs()
        result[name] = io
    return result


def timed(name, models, ios, workspace, output, full):
    native = name in MODES
    key = "raw" if native else name
    start = perf_counter_ns()
    if full or not native:
        models[key].run_with_iobinding(ios[key])
        ios[key].synchronize_outputs()
    if native:
        rows = workspace.run(output, name)
    elapsed = perf_counter_ns() - start
    if not native:
        rows = ios[key].get_outputs()[0].numpy()
    return rows, elapsed / 1000


def test_edges(workspace):
    for _, x in cases([]):
        val = gpu(x)
        expected = reference(x)
        for name in MODES:
            np.testing.assert_array_equal(workspace.run(val, name), expected, err_msg=name)


def main(args, workspace):
    test_edges(workspace)
    names = args.modes.split(",")
    models = {k: session(k + ".onnx", True) for k in names if k not in MODES}
    full = args.images is not None
    if full:
        models["raw"] = session("raw.onnx", True)
        output = ort.OrtValue.ortvalue_from_shape_and_type(SHAPE, np.float32, "cuda", 0)
    files = sorted(args.raw.glob("*.bin"))
    if not files or args.rounds <= 0 or args.rounds % 2 or args.warmup < 0:
        raise ValueError("Need input tensors, positive even rounds and nonnegative warmup")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sample", "round", "position", "variant", "candidates", "us"])
    for step in range(-args.warmup, len(files) * args.rounds):
        r, i = divmod(step if step >= 0 else step + args.warmup, len(files))
        p = files[i]
        raw = np.fromfile(p, np.float32).reshape(SHAPE)
        expected = reference(raw)
        if full:
            value = gpu(preprocess(args.images / (p.stem + ".jpg")))
        else:
            value = output = gpu(raw)
        ios = bindings(models, value, output, full)
        pivot = (i + r // 2) % len(names)
        order = names[pivot:] + names[:pivot]
        if r % 2:
            order.reverse()
        for pos, name in enumerate(order):
            rows, duration = timed(name, models, ios, workspace, output, full)
            np.testing.assert_array_equal(rows, expected, err_msg=f"{name} on {p}")
            if step >= 0:
                writer.writerow([p.stem, r, pos, name, len(rows), round(duration, 3)])
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--images", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    with Filter() as f:
        main(parser.parse_args(), f)
