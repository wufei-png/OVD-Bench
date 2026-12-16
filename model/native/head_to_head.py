"""Alternate both models on identical images, rotating shape order across blocks."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
import csv

import numpy as np

from backends import upload
from compare import gpu
from open_runtime import Runtime
from path_b import Filter
from verify import preprocess
from prompts import COUNTS


def run():
    paths = sorted(Path("../80/images").glob("*.jpg"))[::4]
    if len(paths) != 32:
        raise ValueError("Expected COCO128")
    samples = [np.ascontiguousarray(preprocess(p)) for p in paths]
    image = gpu(samples[0])
    models = ["world", "yoloe"]
    features = {m: np.load(m + ".npy") for m in models}
    with Filter() as workspace, open("paired.csv", "w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["model", "k", "sample", "round", "position", "variant", "us", "candidates"]
        )
        for variant, suffix in [
            ("ort32", ".onnx"),
            ("ort16", "-half.onnx"),
            ("trt16", ".opt5.plan"),
        ]:
            with ExitStack() as stack:
                nets = {m: Runtime(m + suffix, image) for m in models}
                for net in nets.values():
                    stack.callback(net.close)
                for r in range(2):
                    for start in range(0, 32, 8):
                        shift = start // 8
                        order = COUNTS[shift:] + COUNTS[:shift]
                        for k in order if r == 0 else order[::-1]:
                            for m in models:
                                nets[m].bind(features[m][:, :k])
                                for _ in range(2):
                                    nets[m].run(workspace)
                            for i in range(start, start + 8):
                                upload(image, samples[i])
                                for pos, m in enumerate(
                                    models if (i + r) % 2 == 0 else models[::-1]
                                ):
                                    t = perf_counter_ns()
                                    rows = nets[m].run(workspace)
                                    us = (perf_counter_ns() - t) / 1000
                                    writer.writerow(
                                        [
                                            m,
                                            k,
                                            paths[i].stem,
                                            r,
                                            pos,
                                            variant,
                                            round(us, 3),
                                            len(rows),
                                        ]
                                    )
                        file.flush()
                del nets, net
            print(variant, "done", flush=True)


if __name__ == "__main__":
    run()
