"""Compare prompt-dependent predictions and latency, keeping batch at one."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from backends import upload
from compare import gpu
from open_runtime import Runtime, candidates
from path_b import Filter
from prompts import COUNTS
from verify import preprocess


def graphs(tag, k, section):
    if section == "precision":
        return dict(
            ort32=f"{tag}.onnx", ort16=f"{tag}-half.onnx", trt16=f"{tag}.opt5.plan"
        )
    if section == "profiles":
        return {f"opt{n}": f"{tag}.opt{n}.plan" for n in (5, 80)}
    if section == "ort":
        return dict(ort32=f"{tag}.onnx", ort16=f"{tag}-half.onnx")
    files = dict(
        dynamic=f"{tag}.onnx",
        exact=f"{tag}-exact-{k}.onnx",
        padded=f"{tag}-exact-80.onnx",
    )
    if k in (5, 80):
        files.update(frozen=f"{tag}-frozen-{k}.onnx", fold=f"{tag}-fold-{k}.onnx")
    return files


def compare(args):
    paths = sorted(args.images.glob("*.jpg"))
    if len(paths) != 128:
        raise ValueError("Expected COCO128")
    if args.section in ("profiles", "deployment"):
        paths = paths[::4]
    tag = args.model
    text = np.load(tag + ".npy")
    image = gpu(preprocess(paths[0]))
    prefix = tag + "-" + args.section
    with Filter() as w, open(prefix + ".csv", "w") as f, ExitStack() as common:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["k", "round", "sample", "position", "variant", "candidates", "us"]
        )
        persistent = {}
        for k in COUNTS:
            with ExitStack() as stack:
                models = {}
                for name, path in graphs(tag, k, args.section).items():
                    if path not in persistent:
                        model = Runtime(path, image)
                        if name in ("exact", "fold", "frozen"):
                            stack.callback(model.close)
                        else:
                            common.callback(model.close)
                            persistent[path] = model
                    else:
                        model = persistent[path]
                    models[name] = model
                    model.bind(text[:, :k], 80 if name == "padded" else k)
                saved = {}
                for step in range(-12, 2 * len(paths)):
                    r, i = divmod(step if step >= 0 else step + 12, len(paths))
                    p = paths[i]
                    upload(image, np.ascontiguousarray(preprocess(p)))
                    keys = list(models)
                    a = i % len(keys)
                    order = keys[a:] + keys[:a]
                    for pos, key in enumerate(order[::-1] if r else order):
                        m = models[key]
                        start = perf_counter_ns()
                        rows = m.run(w)
                        us = (perf_counter_ns() - start) / 1000
                        idx = key + "_" + p.stem
                        if step < 0:
                            if step == -1:
                                np.testing.assert_array_equal(
                                    rows, candidates(m.output.numpy(), k)
                                )
                            continue
                        if not np.isfinite(rows).all():
                            raise ValueError(idx)
                        if r:
                            np.testing.assert_array_equal(saved[idx], rows)
                        else:
                            saved[idx] = rows.copy()
                        writer.writerow(
                            [k, r, p.stem, pos, key, len(rows), round(us, 3)]
                        )
                    f.flush()
                np.savez(f"{prefix}-{k}.npz", **saved)
                print(tag, args.section, k, len(saved), flush=True)
                del models, m, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["world", "yoloe"])
    parser.add_argument(
        "section", choices=["precision", "deployment", "profiles", "ort"]
    )
    parser.add_argument("--images", type=Path, default=Path("../80/images"))
    compare(parser.parse_args())
