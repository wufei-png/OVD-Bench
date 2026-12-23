"""Export a detector with either dynamic vocabulary size or dynamic image batch."""

import argparse
import torch
import onnx
from ultralytics import YOLOE, YOLOWorld
from ultralytics.nn.modules.head import YOLOEDetect, YOLOESegment


class OpenHead(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.world = name == "world"
        if self.world:
            net = YOLOWorld("yolov8s-worldv2.pt")
        else:
            net = YOLOE("yoloe-v8s-seg.pt")
            head = net.model.model[-1]
            if type(head) is not YOLOESegment:
                raise ValueError("Expected YOLOE-v8 segmentation head")
            # Retain the exact loaded layers and detection behavior. Skip masks.
            head.__class__ = YOLOEDetect
            del head.proto, head.cv5
        self.net = net.model.float().cpu().eval()
        self.net.model[-1].export = True

    def forward(self, images, text):
        if self.world:
            self.net.model[-1].nc = text.shape[1]
            return self.net.predict(images, txt_feats=text)
        return self.net.predict(images, tpe=text)


def emit(net, path, text, dynamic, batch=False):
    axes = {"text": {1: "classes"}, "output0": {1: "channels"}} if dynamic else None
    if batch:
        axes = {"images": {0: "batch"}, "output0": {0: "batch"}}
    net.eval()
    torch.onnx.export(
        net,
        (torch.zeros(1, 3, 1280, 1280), text),
        path,
        input_names=["images", "text"],
        output_names=["output0"],
        opset_version=17,
        dynamo=False,
        dynamic_axes=axes,
    )
    onnx.checker.check_model(str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(11)
    for tag in args.models or ["world", "yoloe"]:
        net = OpenHead(tag)
        if args.batch:
            emit(net, tag + "-batch.onnx", torch.randn(1, 80, 512), False, batch=True)
        else:
            emit(net, tag + ".onnx", torch.randn(1, 5, 512), True)
        print(tag, sum(p.numel() for p in net.parameters()), flush=True)
