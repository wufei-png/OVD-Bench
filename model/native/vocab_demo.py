"""Repeat --words to switch the vocabulary without recreating the detector."""

import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from backends import upload
from compare import gpu
from open_runtime import Runtime
from path_b import Filter
from postprocess import nms, corners
from prompts import Vocabulary, validate
from verify import preprocess


def draw(path, rows, words, dest):
    with Image.open(path) as f:
        im = f.convert("RGB")
    w, h = im.size
    dw, dh = [round(1280 * n / max(im.size)) for n in im.size]
    boxes = (corners(rows) - [((1280 - dw) // 2), ((1280 - dh) // 2)] * 2) * (
        [w / dw, h / dh] * 2
    )
    output = []
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(im)
    for row, b in zip(rows, boxes):
        label = words[int(row[1])]
        a, y, r, t = np.clip(b, 0, [w, h, w, h])
        ax.add_patch(
            plt.Rectangle((a, y), r - a, t - y, ec="#00eecd", fill=False, lw=2)
        )
        ax.text(
            a,
            y,
            f"{label} {row[2]:.2f}",
            va="top",
            color="white",
            backgroundcolor="#062448",
            clip_on=True,
        )
        output.append(dict(label=label, score=float(row[2]), xyxy=[a, y, r, t]))
    ax.axis("off")
    fig.savefig(dest.with_suffix(".jpg"), bbox_inches="tight", dpi=120)
    plt.close(fig)
    dest.with_suffix(".json").write_text(
        json.dumps(dict(image=path.name, prompts=words, detections=output), indent=2)
    )
    print(dest, len(output), "boxes")


def demo(args):
    groups = [validate(x.split(",")) for x in args.words]
    encoder = Vocabulary(args.model)
    image = gpu(preprocess(args.images[0]))
    suffix = {"ort32": ".onnx", "ort16": "-half.onnx", "trt16": ".opt5.plan"}[
        args.backend
    ]
    net = Runtime(args.model + suffix, image)
    directory = Path("demo") / args.model / args.backend
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with Filter() as workspace:
            for j, words in enumerate(groups):
                net.bind(
                    encoder.features(words),
                    80 if args.pad else None,
                    repeat=args.pad == "repeat",
                )
                for i, path in enumerate(args.images):
                    upload(image, np.ascontiguousarray(preprocess(path)))
                    rows = nms(net.run(workspace))
                    draw(path, rows, words, directory / f"set-{j}-image-{i}")
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pad", choices=["zero", "repeat"], help="force an 80-row text input"
    )
    p.add_argument("--model", choices=["world", "yoloe"], default="world")
    p.add_argument("--backend", choices=["ort32", "ort16", "trt16"], default="ort32")
    p.add_argument("--words", action="append", required=True)
    p.add_argument("images", type=Path, nargs="+")
    demo(p.parse_args())
