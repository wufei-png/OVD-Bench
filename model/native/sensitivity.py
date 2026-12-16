"""Hold the person class fixed and vary only the other active prompts."""

import csv
from pathlib import Path
import numpy as np
from compare import gpu
from backends import upload
from open_runtime import Runtime
from path_b import Filter
from postprocess import nms
from verify import preprocess
from prompts import COUNTS


def measure(tag):
    features = np.load(tag + ".npy")
    files = sorted(Path("../80/images").glob("*.jpg"))
    if len(files) != 128:
        raise ValueError("Expected COCO128")
    image = gpu(preprocess(files[0]))
    engine = Runtime(tag + ".onnx", image)
    groups = {str(k): list(range(k)) for k in COUNTS}
    groups["alternate"] = [0, 15, 16, 45, 4]
    groups["reverse"] = [4, 3, 2, 1, 0]
    with Filter() as w, open(tag + "-sensitivity.csv", "w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "sample",
                "set",
                "max_box_delta",
                "max_person_score_delta",
                "crossings",
                "above_cutoff",
                "top_class",
                "after_nms",
            ]
        )
        detections = {}
        for p in files:
            upload(image, np.ascontiguousarray(preprocess(p)))
            for key, ids in groups.items():
                engine.bind(features[:, ids])
                rows = engine.run(w)
                raw = engine.output.numpy()
                person = ids.index(0)
                score = raw[0, 4 + person]
                if key == "1":
                    original = raw[0, :4].copy()
                    base = score.copy()
                picked = rows[rows[:, 1] == person]
                final = nms(picked)
                final[:, 1] = 0
                detections[key + "_" + p.stem] = final
                writer.writerow(
                    [
                        p.stem,
                        key,
                        np.max(np.abs(raw[0, :4] - original)),
                        np.max(np.abs(score - base)),
                        np.count_nonzero((score >= 0.15) != (base >= 0.15)),
                        np.count_nonzero(score >= 0.15),
                        len(picked),
                        len(final),
                    ]
                )
            file.flush()
        np.savez(tag + "-person.npz", **detections)


if __name__ == "__main__":
    for name in ("world", "yoloe"):
        measure(name)
