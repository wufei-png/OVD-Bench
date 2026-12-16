"""Build the T4 comparison locally from the official checkpoint."""

from pathlib import Path
import hashlib
import sys

import torch
from vocabulary import K, LABELS
from export import CHECKPOINT, Detector, YOLOWorld, export
from filter_head import CandidateFilter


class ArgMax(torch.nn.Module):
    def forward(self, output0):
        raw = output0[0]
        score, label = raw[4 : 4 + K].max(dim=0)
        idx = torch.nonzero(score >= 0.15).squeeze(1)
        return torch.cat(
            [
                idx.float()[:, None],
                label.index_select(0, idx).float()[:, None],
                score.index_select(0, idx)[:, None],
                raw[:4].index_select(1, idx).t(),
            ],
            dim=1,
        )


class FirstRelease(torch.nn.Module):
    def forward(self, output0):
        raw = output0[0]
        scores = raw[4 : 4 + K]
        score = scores.amax(dim=0)
        idx = torch.nonzero(score >= 0.15).squeeze(1)
        kept = score.index_select(0, idx)
        priority = torch.arange(K, 0, -1, dtype=scores.dtype, device=scores.device)
        winners = scores.index_select(1, idx) == kept[None, :]
        label = float(K) - (winners.float() * priority[:, None]).amax(dim=0)
        return torch.cat(
            [
                idx.float()[:, None],
                label[:, None],
                kept[:, None],
                raw[:4].index_select(1, idx).t(),
            ],
            dim=1,
        )


if __name__ == "__main__":
    pt = Path(sys.argv[1])
    if hashlib.sha256(pt.read_bytes()).hexdigest() != CHECKPOINT:
        sys.exit("Incorrect checkpoint SHA-256")
    torch.set_num_threads(4)
    model = YOLOWorld(str(pt)).model.cpu().float()
    labels = LABELS
    detector = Detector(model).eval()
    export(detector, Path("raw.onnx"), "output0", labels)
    for key, head in [
        ("orig", ArgMax()),
        ("v1", FirstRelease()),
        ("squeeze", CandidateFilter(cpu=True)),
        ("v11", CandidateFilter()),
    ]:
        torch.onnx.export(
            head.eval(),
            torch.rand(1, 84, 33600),
            key + ".onnx",
            input_names=["output0"],
            output_names=["candidates"],
            dynamic_axes={"candidates": {0: "num_candidates"}},
            opset_version=17,
            dynamo=False,
        )
        if key != "squeeze":
            export(
                torch.nn.Sequential(detector, head),
                Path(f"full-{key}.onnx"),
                "candidates",
                labels,
            )
