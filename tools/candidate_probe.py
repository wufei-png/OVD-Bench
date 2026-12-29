"""Build an output-only probe and a compact reference for the fixed sample."""

import csv
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
from paired import digest, require, write_json
from candidate_replay import CACHE, OUT


def build(graph, dest):
    seals = {
        name: sha
        for sha, name in (
            line.split()
            for line in (OUT.parent / "endpoints/inputs.sha256")
            .read_text()
            .splitlines()
        )
    }
    require(digest(graph) == seals["yoloe26.onnx"], "Production graph")
    require(digest("audit.npz") == CACHE, "Archive")
    model = onnx.load(graph)
    top = [node for node in model.graph.node if node.op_type == "TopK"]
    require(len(top) == 2 and len(model.graph.output) == 1, "Selection path")
    taps = [
        ("/model.23/Concat_10_output_0", TensorProto.FLOAT, [1, 84, 33600]),
        (top[0].output[1], TensorProto.INT64, [1, 300]),
        (top[1].output[1], TensorProto.INT64, [1, 300]),
    ]
    for name, dtype, shape in taps:
        model.graph.output.append(helper.make_tensor_value_info(name, dtype, shape))
    onnx.checker.check_model(model)
    path = dest / "yoloe26-taps.onnx"
    onnx.save(model, path)
    check = onnx.load(path)
    del check.graph.output[1:]
    require(check == onnx.load(graph), "Graph changes beyond outputs")
    write_json(
        dest / "probe.json",
        dict(
            source=digest(graph),
            probe=digest(path),
            taps=taps,
            layout="B,C,N contiguous FP32 xyxy followed by class scores",
        ),
    )
    with (OUT / "sample.csv").open() as stream:
        positions = np.array([int(r["position"]) for r in csv.DictReader(stream)])
    raw = np.load("audit.npz")["raw"][positions]
    data = np.load("returned.npy")
    keep = np.isin(data[:, 0], positions) & (data[:, 2] < 100)
    np.savez(
        dest / "reference.npz",
        raw=raw,
        positions=positions,
        matches=data[keep][:, [0, 1, 3, 8]],
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
