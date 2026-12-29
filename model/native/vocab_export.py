"""Export a detector with either dynamic vocabulary size or dynamic image batch."""

import argparse
import torch
import onnx
from ultralytics import YOLOE, YOLOWorld
from ultralytics.nn.modules.head import YOLOEDetect, YOLOESegment, YOLOESegment26


class Probe26(YOLOEDetect):
    def postprocess(self, preds):
        return super().postprocess(preds), preds.transpose(1, 2)


class Ranked26(torch.nn.Module):
    def __init__(self, probe=False):
        super().__init__()
        self.probe = probe
        self.net = YOLOE("yoloe-26s-seg.pt").model.float().cpu().eval()
        head = self.net.model[-1]
        if (
            type(head) is not YOLOESegment26
            or self.net.text_model != "mobileclip2:b"
            or head.is_fused
            or hasattr(head, "lrpc")
            or not head.end2end
            or head.agnostic_nms
            or head.max_det != 300
            or any(branch is None for branch in head.one2one.values())
        ):
            raise ValueError(
                "Expected unfused text-prompted YOLOE-26s with class-aware TopK"
            )
        head.__class__ = Probe26 if probe else YOLOEDetect
        del head.proto, head.cv5, head.one2one_cv5
        head.export = True

    def forward(self, images, text):
        return self.net.predict(images, tpe=text)


class OpenHead(torch.nn.Module):
    def __init__(self, name, world_weights="yolov8s-worldv2.pt"):
        super().__init__()
        self.world = name == "world"
        if self.world:
            net = YOLOWorld(world_weights)
        elif name == "yoloe":
            net = YOLOE("yoloe-v8s-seg.pt")
            head = net.model.model[-1]
            if type(head) is not YOLOESegment:
                raise ValueError("Expected YOLOE-v8 segmentation head")
            # Retain the exact loaded layers and detection behavior. Skip masks.
            head.__class__ = YOLOEDetect
            del head.proto, head.cv5
        else:
            raise ValueError(f"Unknown dense model {name}")
        self.net = net.model.float().cpu().eval()
        self.net.model[-1].export = True

    def forward(self, images, text):
        if self.world:
            self.net.model[-1].nc = text.shape[1]
            return self.net.predict(images, txt_feats=text)
        return self.net.predict(images, tpe=text)


def emit(net, path, text, dynamic, batch=False):
    axes = {"text": {1: "classes"}, "output0": {1: "channels"}} if dynamic else None
    outputs = ["output0"]
    if isinstance(net, Ranked26):
        if batch or not dynamic:
            raise ValueError("YOLOE-26 requires exact dynamic vocabulary and B=1")
        axes = {"text": {1: "classes"}}
        if net.probe:
            outputs.append("dense")
            axes["dense"] = {1: "channels"}
    if batch:
        axes = {"images": {0: "batch"}, "output0": {0: "batch"}}
    net.eval()
    torch.onnx.export(
        net,
        (torch.zeros(1, 3, 1280, 1280), text),
        path,
        input_names=["images", "text"],
        output_names=outputs,
        opset_version=17,
        dynamo=False,
        dynamic_axes=axes,
    )
    if isinstance(net, Ranked26):
        model = onnx.load(path)
        graph = model.graph
        ops = [node.op_type for node in graph.node]
        if (
            [item.name for item in graph.input] != ["images", "text"]
            or ops.count("TopK") != 2
            or "NonMaxSuppression" in ops
        ):
            raise ValueError("Expected runtime text and two TopK stages without NMS")
        for dim, size in zip(
            graph.output[0].type.tensor_type.shape.dim, (1, 300, 6), strict=True
        ):
            dim.dim_value = size
        onnx.save(model, path)
    onnx.checker.check_model(str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(11)
    for tag in args.models or ["world", "yoloe"]:
        if tag in ("yoloe26", "yoloe26-probe"):
            net = Ranked26(probe=tag.endswith("-probe"))
        else:
            net = OpenHead(tag)
        if args.batch:
            emit(net, tag + "-batch.onnx", torch.randn(1, 80, 512), False, batch=True)
        else:
            emit(net, tag + ".onnx", torch.randn(1, 5, 512), True)
        print(tag, sum(p.numel() for p in net.parameters()), flush=True)
