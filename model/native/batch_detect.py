"""Emit ordered JSON lines with class-aware NMS in 1280 x 1280 input coordinates."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from backends import NAMES, backend
from path_b import Filter
from pipeline import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--backend", choices=NAMES, default="ort32")
    parser.add_argument("--workers", type=int, choices=range(5), default=2,
                        help="preprocessing threads, 0 for serial execution")
    args = parser.parse_args()
    image = ort.OrtValue.ortvalue_from_shape_and_type((1, 3, 1280, 1280), np.float32, "cuda", 0)
    with ExitStack() as stack:
        workspace = stack.enter_context(Filter())
        detector = backend(args.backend, image, stack)
        results = run(args.images, image, detector, workspace, args.workers)
        for path, rows in zip(args.images, results, strict=True):
            print(json.dumps({"image": path.name, "detections": rows.tolist()}))


if __name__ == "__main__":
    main()
