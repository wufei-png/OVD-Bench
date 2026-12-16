"""Export just the score filter. No detector weights are read or stored."""
import onnx
import torch


class CandidateFilter(torch.nn.Module):
    def forward(self, output0):
        raw = output0[0]
        scores = raw[4:76]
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
    path = "candidate-filter-72.onnx"
    torch.onnx.export(
        CandidateFilter().eval(), torch.rand(1, 84, 33600), path,
        input_names=["output0"], output_names=["candidates"],
        dynamic_axes={"candidates": {0: "num_candidates"}},
        opset_version=17, dynamo=False,
    )
    model = onnx.load(path)
    onnx.checker.check_model(model)
    if model.graph.initializer:
        raise RuntimeError("Unexpected parameters")
