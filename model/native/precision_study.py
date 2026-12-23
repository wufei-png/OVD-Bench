"""Collect candidate arrays and synchronized timings for the two T4 studies."""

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
from postprocess import nms
from prompts import COUNTS
from verify import preprocess


def graph(name, backend, opt=5):
    return (
        name
        + {"ort32": ".onnx", "ort16": "-half.onnx", "trt16": f".opt{opt}.plan"}[backend]
    )


def check_output(net, rows, active):
    raw = net.output.numpy()
    for image, result in zip(raw, rows, strict=True):
        np.testing.assert_array_equal(result, candidates(image[None], active))


def padding(model, backend, paths, text, workspace):
    image = gpu(preprocess(paths[0]))
    with ExitStack() as stack:
        dynamic = Runtime(graph(model, backend), image)
        stack.callback(dynamic.close)
        if model == "world":
            masked = Runtime(graph("world-mask", backend), image)
            stack.callback(masked.close)
        for count in COUNTS:
            cases = [
                ("exact", dynamic, count, False, False),
                ("zero", dynamic, 80, False, False),
                ("repeat", dynamic, 80, True, False),
            ]
            if model == "world":
                cases.extend(
                    [
                        ("zero_control", masked, 80, False, False),
                        ("repeat_control", masked, 80, True, False),
                        ("mask", masked, 80, False, True),
                    ]
                )
            saved = {}
            for path in paths:
                upload(image, np.ascontiguousarray(preprocess(path)))
                for case, net, capacity, repeat, mask in cases:
                    net.bind(text[:, :count], capacity, repeat, mask=mask)
                    rows = net.run(workspace)
                    check_output(net, [rows], count)
                    saved[f"{case}-{path.stem}"] = rows.copy()
                if count == 80:
                    for case, control in (
                        ("zero", "exact"),
                        ("repeat", "exact"),
                        ("mask", "zero_control"),
                        ("repeat_control", "zero_control"),
                    ):
                        if f"{case}-{path.stem}" in saved:
                            np.testing.assert_array_equal(
                                saved[f"{case}-{path.stem}"],
                                saved[f"{control}-{path.stem}"],
                            )
            np.savez(f"padding-{model}-{backend}-{count}.npz", **saved)
            print("padding", model, backend, count, len(saved), flush=True)


def batches(model, backend, paths, text, workspace):
    sizes = (1, 2, 4, 8)
    buffers = {size: gpu(np.zeros((size, 3, 1280, 1280), np.float32)) for size in sizes}
    prefix = f"batch-{model}-{backend}"
    saved = {}
    with ExitStack() as stack, open(prefix + ".csv", "w") as file:
        net = Runtime(graph(model + "-batch", backend, 4), buffers[1])
        stack.callback(net.close)
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "round",
                "block",
                "position",
                "batch",
                "first_image",
                "candidates",
                "boxes",
                "ordered_us",
                "nms_end_us",
            ]
        )
        for block in range(4):
            group = paths[block * 32 : (block + 1) * 32]
            samples = np.ascontiguousarray(
                np.concatenate([preprocess(path) for path in group])
            )
            for size, image in buffers.items():
                net.bind(text, image=image)
                for start in range(0, len(group), size):
                    upload(image, samples[start : start + size])
                    rows = net.run(workspace, batched=True)
                    check_output(net, rows, 80)
                    for path, result in zip(
                        group[start : start + size], rows, strict=True
                    ):
                        saved[f"{size}-{path.stem}"] = result.copy()
            for round_id in range(4):
                shift = (block + round_id) % len(sizes)
                for position, size in enumerate(sizes[shift:] + sizes[:shift]):
                    image = buffers[size]
                    net.bind(text, image=image)
                    upload(image, samples[:size])
                    for _ in range(3):
                        net.run(workspace, batched=True)
                    for start in range(0, len(group), size):
                        upload(image, samples[start : start + size])
                        begin = perf_counter_ns()
                        rows = net.run(workspace, batched=True)
                        ordered = perf_counter_ns()
                        boxes = [nms(result) for result in rows]
                        end = perf_counter_ns()
                        writer.writerow(
                            [
                                round_id,
                                block,
                                position,
                                size,
                                group[start].stem,
                                sum(map(len, rows)),
                                sum(map(len, boxes)),
                                (ordered - begin) / 1000,
                                (end - begin) / 1000,
                            ]
                        )
                        for path, result in zip(
                            group[start : start + size], rows, strict=True
                        ):
                            key = f"{size}-{path.stem}"
                            np.testing.assert_array_equal(saved[key], result)
                    file.flush()
            print("batch", model, backend, block, len(saved), flush=True)
    np.savez(prefix + ".npz", **saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["padding", "batch"])
    parser.add_argument("model", choices=["world", "yoloe"])
    parser.add_argument("backend", choices=["ort32", "ort16", "trt16"])
    args = parser.parse_args()
    files = sorted(Path("../80/images").glob("*.jpg"))
    features = np.load(args.model + ".npy")
    if (
        len(files) != 128
        or features.shape != (1, 80, 512)
        or not np.isfinite(features).all()
    ):
        raise ValueError("Expected COCO128 and 80 embeddings")
    with Filter() as workspace:
        study = padding if args.study == "padding" else batches
        study(args.model, args.backend, files, features, workspace)
