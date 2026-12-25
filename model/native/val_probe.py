"""Observe the existing mask graph without introducing new interventions."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from attention import BLOCKS
from paired import assignment, groups, hashed, load_image, require, table, write_json


def instrument():
    model = onnx.load("world-mask.onnx")
    nodes = {node.name: node for node in model.graph.node}
    for block in BLOCKS:
        for suffix, rank in (("Einsum", 5), ("Sigmoid", 4), ("Reshape_3", 4)):
            name = nodes[f"/model.{block}/attn/{suffix}"].output[0]
            model.graph.output.append(
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, [None] * rank
                )
            )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def probe(run, images):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        instrument(),
        options,
        providers=[
            (
                "CUDAExecutionProvider",
                dict(use_tf32=0, cudnn_conv_algo_search="HEURISTIC"),
            )
        ],
    )
    require(
        session.get_provider_options()["CUDAExecutionProvider"]["use_tf32"] == "0",
        "TF32",
    )
    embeddings = np.load("world.npy")
    for group in groups():
        base = group[0]
        if base.family != "A":
            continue
        active = base.active
        signatures = {}
        for setting in group:
            with np.load(run / base.group / "0" / (setting.case + ".npz")) as archive:
                signatures[setting.case] = archive["raw"][:16]
        for index, item in enumerate(images[:16]):
            image = load_image(item)
            for setting in group:
                text = np.zeros_like(embeddings)
                text[:, :active] = embeddings[:, :active]
                if setting.case.startswith("repeat"):
                    text[:, active:] = embeddings[:, :1]
                keep = np.arange(80) < (active if setting.case == "mask" else 80)
                raw, *features = session.run(
                    None,
                    dict(images=image, text=text, keep=keep.reshape(1, 1, 1, 1, 80)),
                )
                equal = hashed(raw[0]) == signatures[setting.case][index]
                if setting == base:
                    baseline = features
                for pos, block in enumerate(BLOCKS):
                    logits, gates, gated = features[3 * pos : 3 * pos + 3]
                    maximum = logits[..., :active].max(-1)
                    margin = logits[..., active:].max(-1) - maximum
                    location = np.unravel_index(margin.argmax(), margin.shape)
                    yield dict(
                        setting=setting.name,
                        image=item["id"],
                        block=block,
                        identical=int(equal),
                        slots=margin.size,
                        wins=int((margin > 0).sum()),
                        ties=int((margin == 0).sum()),
                        min_margin=margin.min(),
                        max_margin=margin.max(),
                        peak_slot="/".join(map(str, location)),
                        active_max=maximum[location],
                        inactive_logit=logits[location][active:].max(),
                        gate=gates[location],
                        gate_delta=abs(gates - baseline[3 * pos + 1]).max(),
                        feature_delta=abs(gated - baseline[3 * pos + 2]).max(),
                    )


def placement(run, item):
    import json
    from compare import gpu
    from paired_collect import open_net, bind
    from path_b import Filter

    with Filter() as workspace:
        for group in groups():
            base = group[0]
            if base.family != "B" or base.backend == "trt16":
                continue
            buffer = gpu(load_image(item))
            net = open_net(base, buffer, run / base.group)
            bind(net, base, np.load(base.model + ".npy"), buffer)
            net.run(workspace, batched=True)
            trace = Path(net.session.end_profiling())
            nodes = {
                event["name"]: event["args"]["provider"]
                for event in json.loads(trace.read_text())
                if event.get("args", {}).get("provider")
            }
            require("CUDAExecutionProvider" in nodes.values(), base.group)
            write_json(run / (base.group + "-placement.json"), nodes)
            net.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    images = assignment(args.run, True)
    table(args.run / "probe.csv", probe(args.run, images))
    placement(args.run, images[0])
