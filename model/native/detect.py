"""Run the native path on images and print ordered candidates as JSON lines."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from engine import Detector
from path_b import Filter, MODES
from verify import preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--mode", choices=MODES, default="mapped")
    parser.add_argument("--conv-search", choices=("DEFAULT", "HEURISTIC"), default="DEFAULT",
                        help="HEURISTIC can change FP32 scores and coordinates")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="capture and replay the fixed-shape detector on compatible GPUs")
    args = parser.parse_args()
    image = ort.OrtValue.ortvalue_from_shape_and_type((1, 3, 1280, 1280), np.float32, "cuda", 0)
    detector = Detector(image, args.conv_search, graph=args.cuda_graph)
    with Filter() as workspace:
        for path in args.images:
            image.update_inplace(np.ascontiguousarray(preprocess(path)))
            detector.io.synchronize_inputs()
            rows = detector.run(workspace, args.mode)
            print(json.dumps({"image": path.name, "candidates": rows.tolist()}))


if __name__ == "__main__":
    main()
