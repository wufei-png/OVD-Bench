"""Convert the official Ultralytics checkpoint to a fixed-vocabulary ONNX detector."""

# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from vocabulary import K, IDS, LABELS
from ultralytics import YOLOWorld

from filter_head import CandidateFilter

CHECKPOINT = "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792"
TARGET = f"yolov8s-worldv2-coco{K}-1280"


class Detector(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.detector = model
        self.detector.model[-1].export = True
        features = model.txt_feats.detach().float().clone()
        if features.shape != (1, 80, 512):
            raise ValueError("Expected 80 embedded prompts")
        if [model.names[i] for i in IDS] != LABELS:
            raise ValueError("Checkpoint labels differ from COCO")
        features[:, :K] = features[:, list(IDS)].clone()
        features[:, K:] = 0
        self.register_buffer("features", features)

    def forward(self, images):
        return self.detector.predict(images, txt_feats=self.features)


def export(module, filename, output, labels):
    module.eval()
    torch.onnx.export(
        module,
        torch.zeros(1, 3, 1280, 1280),
        filename,
        input_names=["images"],
        output_names=[output],
        dynamic_axes={output: {0: "num_candidates"}}
        if output == "candidates"
        else None,
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(filename)
    onnx.helper.set_model_props(
        graph,
        {
            "source": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt",
            "source_sha256": CHECKPOINT,
            "license": "AGPL-3.0 (Ultralytics YOLOv8s-worldv2)",
            "conversion": f"fixed {K} prompts, zero-padded to 80. " + output,
            "labels": json.dumps(labels),
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, filename)
    print(filename, hashlib.sha256(filename.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--raw", action="store_true", help="also write a full-output reference"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="export ReduceMax for CPU inference"
    )
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT:
        parser.error(
            "Expected the official v8.3.0 release checkpoint. Check its SHA-256."
        )
    torch.set_num_threads(4)
    model = YOLOWorld(str(args.checkpoint)).model.cpu().float()
    names = LABELS
    base = Detector(model).eval()
    if args.raw:
        export(base, Path(TARGET + "-raw.onnx"), "output0", names)
    suffix = "-compact-cpu.onnx" if args.cpu else "-compact.onnx"
    compact = torch.nn.Sequential(base, CandidateFilter(cpu=args.cpu))
    export(compact, Path(TARGET + suffix), "candidates", names)
