"""Count box changes on the original, uninstrumented dynamic graph."""

import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort

from attention import ids, inputs
from postprocess import corners, nms
from verify import preprocess, reference


def match(ref, test):
    boxes = corners(ref)
    used = np.zeros(len(ref), dtype=bool)
    hits = []
    for row, b in zip(test, corners(test)):
        if used.all():
            break
        overlap = np.minimum(boxes[:, 2:], b[2:]) - np.maximum(boxes[:, :2], b[:2])
        inter = np.maximum(overlap, 0).prod(axis=1)
        union = (
            np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
            + np.prod(b[2:] - b[:2])
            - inter
        )
        iou = inter / np.maximum(union, 1e-9)
        iou[used | (ref[:, 1] != row[1])] = 0
        best = iou.argmax()
        if iou[best] >= 0.5:
            hits.append(iou[best])
            used[best] = True
    return hits


def run(args, file):
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        "world.onnx", options, providers=["CPUExecutionProvider"]
    )
    text = np.load("world.npy")
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(
        "image,before_diff,after_diff,exact_count,zero_count,iou50_matches,min_matched_iou,score_delta,box_delta".split(
            ","
        )
    )
    files = sorted(args.images.glob("*.jpg"))
    if len(files) != 128:
        raise ValueError("Expected COCO128")
    for path in files:
        image = np.ascontiguousarray(preprocess(path))

        def detect(mode):
            value = inputs(text, mode)["text"]
            raw = session.run(None, dict(images=image, text=value))[0]
            if mode == "exact":
                raw = np.pad(raw, ((0, 0), (0, 79), (0, 0)))
            rows = reference(raw, 1)
            return raw[:, :5], ids(rows), nms(rows)

        a, left, ref = detect("exact")
        b, right, test = detect("zero")
        hits = match(ref, test)
        writer.writerow(
            [
                path.stem,
                len(left ^ right),
                len(ids(ref) ^ ids(test)),
                len(ref),
                len(test),
                len(hits),
                min(hits, default=""),
                abs(a[:, 4] - b[:, 4]).max(),
                abs(a[:, :4] - b[:, :4]).max(),
            ]
        )
        file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("../80/images"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("boxes.csv"))
    args = parser.parse_args()
    with args.out.open("w") as file:
        run(args, file)
