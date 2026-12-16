"""Validate dynamic decoding, prompt order and the YOLOE detection-only graph."""

import csv
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort
import torch

from prompts import COUNTS
from verify import preprocess
from vocab_export import YOLOE, OpenHead


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check(files):
    torch.set_num_threads(4)
    for tag in ("world", "yoloe"):
        dynamic = session(tag + ".onnx")
        features = np.load(tag + ".npy")
        image = preprocess(files[0])
        with open(tag + "-raw.csv", "w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["k", "mode", "max_box_delta", "max_score_delta"])
            for k in COUNTS:
                text = features[:, :k]
                feed = {"images": image, "text": text}
                base = dynamic.run(None, feed)[0]
                if base.shape != (1, 4 + k, 33600) or not np.isfinite(base).all():
                    raise ValueError("Dynamic output shape or finiteness")
                modes = ["exact", "reverse"]
                if k in (5, 80):
                    modes += ["frozen", "fold"]
                for key in modes:
                    if key == "reverse":
                        out = dynamic.run(
                            None, dict(images=image, text=text[:, ::-1].copy())
                        )[0]
                        out = np.concatenate([out[:, :4], out[:, 4:][:, ::-1]], axis=1)
                    else:
                        model = session(f"{tag}-{key}-{k}.onnx")
                        out = model.run(
                            None, feed if key == "exact" else {"images": image}
                        )[0]
                    d = np.abs(base - out)
                    w.writerow([k, key, d[:, :4].max(), d[:, 4:].max()])
                    if key == "exact":
                        np.testing.assert_allclose(base, out, rtol=1e-5, atol=1e-5)
                    else:
                        np.testing.assert_allclose(
                            base[:, :4], out[:, :4], atol=0.01, rtol=1e-5
                        )
                        np.testing.assert_allclose(
                            base[:, 4:], out[:, 4:], atol=0.0001, rtol=1e-5
                        )
    seg = YOLOE("yoloe-v8s-seg.pt").model.float().eval()
    seg.model[-1].export = True
    detector = OpenHead("yoloe").eval()
    t = torch.from_numpy(features)
    with torch.inference_mode(), open("mask-check.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sample", "max_delta"])
        for p in files:
            x = torch.from_numpy(preprocess(p))
            a = seg.predict(x, tpe=t)[0][:, :84]
            b = detector(x, t)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            w.writerow([p.stem, float((a - b).abs().max())])
            f.flush()


if __name__ == "__main__":
    paths = sorted(Path(sys.argv[1]).glob("*.jpg"))
    if len(paths) != 128:
        raise ValueError("Expected COCO128")
    check(paths)
