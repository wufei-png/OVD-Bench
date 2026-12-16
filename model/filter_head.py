"""Export just the score filter. No detector weights are read or stored."""
import argparse

import onnx
import torch


class CandidateFilter(torch.nn.Module):
    def __init__(self, *, cpu=False):
        super().__init__()
        self.use_pool = not cpu

    def forward(self, output0):
        # Squeeze the unit batch dimension without gathering all 84 rows.
        raw = output0.squeeze(0)
        scores = raw[4:76]
        if self.use_pool:
            # One 72-row window per location. Pool scores only, never indices.
            score = torch.nn.functional.max_pool2d(scores[None, None], (72, 1)).flatten()
        else:
            score = scores.amax(dim=0)
        idx = torch.nonzero(score >= 0.15).squeeze(1)
        kept = score.index_select(0, idx)
        # ORT 1.17.1 falls back to CPU for ArgMax. Favor the first class
        # on ties using exactly representable priorities from 72 down to 1.
        priority = torch.arange(72, 0, -1, dtype=scores.dtype, device=scores.device)
        winners = scores.index_select(1, idx) == kept[None, :]
        label = 72.0 - (winners.float() * priority[:, None]).amax(dim=0)
        return torch.cat([
            idx.float()[:, None],
            label[:, None],
            kept[:, None],
            raw[:4].index_select(1, idx).t(),
        ], dim=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="export ReduceMax for CPU inference")
    args = parser.parse_args()
    path = "candidate-filter-72-cpu.onnx" if args.cpu else "candidate-filter-72.onnx"
    torch.onnx.export(
        CandidateFilter(cpu=args.cpu).eval(), torch.rand(1, 84, 33600), path,
        input_names=["output0"], output_names=["candidates"],
        dynamic_axes={"candidates": {0: "num_candidates"}},
        opset_version=17, dynamo=False,
    )
    model = onnx.load(path)
    onnx.checker.check_model(model)
    if model.graph.initializer:
        raise RuntimeError("Unexpected parameters")
