"""Trace the person prompt and intervene only at four text reductions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as TP, helper as h

from postprocess import nms
from verify import preprocess, reference

BLOCKS = (12, 15, 18, 21)
CASES = {
    "exact": (),
    "zero": (),
    "repeat": (),
    "mask_all": BLOCKS,
    "zero_logits": BLOCKS,
    **{f"mask_{i}": (i,) for i in BLOCKS},
}


def instrument(model):
    graph = model.graph
    nodes = list(graph.node)
    named = {node.name: node for node in nodes}
    del graph.node[:]
    graph.input.append(h.make_tensor_value_info("fill", TP.FLOAT, []))
    traced = []
    for node in nodes:
        if node.op_type == "ReduceMax" and "/attn/" in node.name:
            i = int(node.name.split("/")[1].split(".")[1])
            base = f"/model.{i}/attn/"
            score = named[base + "Einsum"].output[0]
            attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
            if node.input[0] != score or attrs["axes"] != [-1]:
                raise ValueError("Unexpected prompt reduction")
            mask = f"drop_{i}"
            graph.input.append(h.make_tensor_value_info(mask, TP.BOOL, ["classes"]))
            graph.node.append(
                h.make_node("Where", [mask, "fill", score], [mask + "_out"])
            )
            node.input[0] = mask + "_out"
            for suffix, rank in [
                ("gl/Add", 3),
                ("Einsum", 5),
                ("Sigmoid", 4),
                ("Reshape_3", 4),
            ]:
                name = named[base + suffix].output[0]
                graph.output.append(
                    h.make_tensor_value_info(name, TP.FLOAT, [None] * rank)
                )
            traced.append(i)
        graph.node.append(node)
    if tuple(traced) != BLOCKS:
        raise ValueError("Expected YOLOv8s-worldv2 attention blocks")
    onnx.checker.check_model(model)
    return model.SerializeToString()


def inputs(text, case):
    if case == "exact":
        x = text[:, :1].copy()
    elif case == "repeat":
        x = np.repeat(text[:, :1], 80, axis=1)
    else:
        x = np.zeros_like(text)
        x[:, :1] = text[:, :1]
    feed = dict(
        text=x, fill=np.array(0 if case == "zero_logits" else -np.inf, dtype=np.float32)
    )
    for i in BLOCKS:
        feed[f"drop_{i}"] = (np.arange(x.shape[1]) > 0) & (i in CASES[case])
    return feed


def ids(rows):
    return {(int(r[0]), int(r[1])) for r in rows}


def run(args, file):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = args.threads
    session = ort.InferenceSession(
        instrument(onnx.load("world.onnx")), opt, providers=["CPUExecutionProvider"]
    )
    text = np.load("world.npy")
    if text.shape != (1, 80, 512) or text.dtype != np.float32:
        raise ValueError("Expected the COCO80 World embeddings")
    files = sorted(args.images.glob("*.jpg"))
    if len(files) != 128:
        raise ValueError("Expected COCO128")
    writer = csv.writer(file, lineterminator="\n")
    fields = ("slots", "pad_wins", "bias_norm", "gate_delta", "feature_delta")
    writer.writerow(
        [
            "image",
            "case",
            "before_diff",
            "after_diff",
            "score_delta",
            "box_delta",
            *[f"b{i}_{f}" for i in BLOCKS for f in fields],
        ]
    )
    for path in files[args.start : args.start + args.limit]:
        image = np.ascontiguousarray(preprocess(path))
        for case in CASES:
            raw, *trace = session.run(None, dict(images=image, **inputs(text, case)))
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite detector output")
            active = raw[:, :5]
            rows = reference(np.pad(active, ((0, 0), (0, 79), (0, 0))), 1)
            before, after = ids(rows), ids(nms(rows))
            if case == "exact":
                ref, ref_before, ref_after = active, before, after
                baseline = trace
            metrics = []
            for j in range(0, len(trace), 4):
                proj, scores, gates, features = trace[j : j + 4]
                # Count strict wins before intervention, one per head and pixel.
                wins = (
                    int(np.sum(scores[..., 1:].max(-1) > scores[..., 0]))
                    if case != "exact"
                    else 0
                )
                bias = (
                    np.linalg.norm(proj[0, 1])
                    if case not in ("exact", "repeat")
                    else ""
                )
                metrics.extend(
                    [
                        scores[..., 0].size,
                        wins,
                        bias,
                        abs(gates - baseline[j + 2]).max(),
                        abs(features - baseline[j + 3]).max(),
                    ]
                )
            writer.writerow(
                [
                    path.stem,
                    case,
                    len(before ^ ref_before),
                    len(after ^ ref_after),
                    abs(active[:, 4] - ref[:, 4]).max(),
                    abs(active[:, :4] - ref[:, :4]).max(),
                    *metrics,
                ]
            )
        file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("../80/images"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("attention.csv"))
    args = parser.parse_args()
    if not 0 <= args.start < 128 or not 1 <= args.limit <= 128 or args.threads < 1:
        parser.error("Expected 1..128 images and positive thread count")
    with args.out.open("w") as file:
        run(args, file)
