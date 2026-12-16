"""Export an image-only detector for a user-specified vocabulary."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort

from deployment import OpenHead, export_fixed
from prompts import Vocabulary, validate
from verify import preprocess


def freeze(tag, words, image):
    names = validate(words.split(","))
    root = (
        Path("fixed")
        / tag
        / hashlib.sha256(json.dumps(names).encode()).hexdigest()[:16]
    )
    root.mkdir(exist_ok=True, parents=True)
    text = torch.from_numpy(Vocabulary(tag).features(names))
    model = OpenHead(tag).eval()
    x = preprocess(image)
    arrays = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    for fold in (False, True):
        path = root / ("folded.onnx" if fold else "frozen.onnx")
        export_fixed(model, text, fold, path)
        s = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        out = s.run(None, {"images": x})[0]
        if out.shape != (1, 4 + len(names), 33600) or not np.isfinite(out).all():
            raise ValueError("Invalid fixed output")
        arrays.append(out)
    a, b = arrays
    np.testing.assert_allclose(a[:, :4], b[:, :4], atol=0.01, rtol=1e-5)
    np.testing.assert_allclose(a[:, 4:], b[:, 4:], atol=0.0001, rtol=1e-5)
    (root / "labels.json").write_text(json.dumps(names, indent=2))
    print(root, "maximum score delta", float(np.max(abs(a[:, 4:] - b[:, 4:]))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["world", "yoloe"])
    p.add_argument("words")
    p.add_argument("image", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    freeze(args.model, args.words, args.image)
