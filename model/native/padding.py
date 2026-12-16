"""Compare ways of filling unused embedding rows in a fixed 80-row input."""

import csv
from pathlib import Path
import numpy as np
from backends import upload
from compare import gpu
from open_runtime import Runtime
from path_b import Filter
from postprocess import nms
from prompts import COUNTS
from verify import preprocess


def run(tag):
    texts = np.load(tag + ".npy")
    paths = sorted(Path("../80/images").glob("*.jpg"))
    if len(paths) != 128:
        raise ValueError("Expected COCO128")
    image = gpu(preprocess(paths[0]))
    dynamic = Runtime(tag + ".onnx", image)
    fixed = Runtime(tag + "-exact-80.onnx", image)
    with Filter() as w, open(tag + "-padding.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "image",
                "k",
                "pad",
                "candidate_ids_match",
                "post_nms_ids_match",
                "max_shared_score_change",
            ]
        )
        for p in paths:
            upload(image, np.ascontiguousarray(preprocess(p)))
            for k in COUNTS:
                text = texts[:, :k]
                dynamic.bind(text)
                target = dynamic.run(w).copy()
                ref = {tuple(x[:2]): x[2] for x in target}
                ids = set(map(tuple, nms(target)[:, :2]))
                for method in ("zero", "repeat"):
                    fixed.bind(text, 80, repeat=method == "repeat")
                    test = fixed.run(w)
                    scores = {tuple(x[:2]): x[2] for x in test}
                    delta = max(
                        (abs(scores[i] - ref[i]) for i in ref.keys() & scores.keys()),
                        default=0.0,
                    )
                    writer.writerow(
                        [
                            p.stem,
                            k,
                            method,
                            int(ref.keys() == scores.keys()),
                            int(ids == set(map(tuple, nms(test)[:, :2]))),
                            delta,
                        ]
                    )
            f.flush()


if __name__ == "__main__":
    for tag in ("world", "yoloe"):
        run(tag)
        print(tag, "done", flush=True)
