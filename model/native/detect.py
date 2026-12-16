"""Run the native path on images and print ordered candidates as JSON lines."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from compare import bindings, gpu, timed
from path_b import Filter, MODES, SHAPE
from verify import preprocess, session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--mode", choices=MODES, default="mapped")
    args = parser.parse_args()
    models = {"raw": session("raw.onnx", True)}
    output = ort.OrtValue.ortvalue_from_shape_and_type(SHAPE, np.float32, "cuda", 0)
    with Filter() as workspace:
        for path in args.images:
            value = gpu(preprocess(path))
            ios = bindings(models, value, output, True)
            rows, _ = timed(args.mode, models, ios, workspace, output, True)
            print(json.dumps({"image": path.name, "candidates": rows.tolist()}))


if __name__ == "__main__":
    main()
