"""Compare exact, fixed-vocabulary and folded detection heads."""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

from prompts import COUNTS
from vocab_export import OpenHead, emit, YOLOE
from verify import preprocess


class Frozen(nn.Module):
    def __init__(self, net, text, fold):
        super().__init__()
        self.net = copy.deepcopy(net).eval()
        self.register_buffer("text", text)
        if fold:
            head = self.net.net.model[-1]
            if not net.world:
                head.fuse(head.get_tpe(text))
            else:
                for cls, norm in zip(head.cv3, head.cv4):
                    conv = fuse_conv_bn_eval(cls[-1], norm.norm)
                    proj = F.normalize(text[0], dim=-1) * norm.logit_scale.exp()
                    result = nn.Conv2d(conv.in_channels, len(proj), 1)
                    result.weight.copy_(
                        (proj @ conv.weight.flatten(1))[:, :, None, None]
                    )
                    result.bias.copy_(proj @ conv.bias + norm.bias)
                    cls[-1] = result
                    norm.fuse()

    def forward(self, images):
        return self.net(images, self.text)


def export_fixed(net, text, fold, path):
    with torch.no_grad():
        fixed = Frozen(net, text, fold).eval()
        torch.onnx.export(
            fixed,
            torch.zeros(1, 3, 1280, 1280),
            path,
            input_names=["images"],
            output_names=["output0"],
            opset_version=17,
            dynamo=False,
        )
        return fixed


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(11)
    x = torch.from_numpy(preprocess(Path("../80/images/000000000009.jpg")))
    for name in ("world", "yoloe"):
        net = OpenHead(name).eval()
        emb = torch.from_numpy(np.load(name + ".npy"))
        if name == "yoloe":
            seg = YOLOE("yoloe-v8s-seg.pt").model.float().eval()
            seg.model[-1].export = True
        for k in COUNTS:
            text = emb[:, :k].contiguous()
            with torch.no_grad():
                base = net(x, text)
                if name == "yoloe":
                    original = seg.predict(x, tpe=text)[0][:, : 4 + k]
                    print("seg", k, float((base - original).abs().max()), flush=True)
                    torch.testing.assert_close(base, original, atol=1e-5, rtol=1e-5)
            emit(net, f"{name}-exact-{k}.onnx", text, False)
            if k in (5, 80):
                for flag in (False, True):
                    mode = "fold" if flag else "frozen"
                    fixed = export_fixed(net, text, flag, f"{name}-{mode}-{k}.onnx")
                    with torch.no_grad():
                        delta = (fixed(x) - base).abs()
                        print(
                            name,
                            k,
                            mode,
                            float(delta[:, :4].max()),
                            float(delta[:, 4:].max()),
                            flush=True,
                        )
