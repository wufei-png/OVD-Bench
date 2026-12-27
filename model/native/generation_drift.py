"""Fixed v8s diagnostic contrasts, not a replacement acceptance gate."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLOE

from check_generations import session
from drift_review import review, samples
from generation_run import device, guard, placement
from paired import digest, hashed, load_image, require, table, write_json
from vocab_export import OpenHead

GRAPH = "yoloe.onnx"
UNFOLDED = "unfolded.onnx"
ARCHIVE = "first-yoloe-numeric.npz"


def parameters(graph):
    return {
        value.name: onnx.numpy_helper.to_array(value) for value in graph.initializer
    }


def bridges(adapter):
    torch.onnx.export(
        deepcopy(adapter),
        (torch.zeros(1, 3, 1280, 1280), torch.zeros(1, 5, 512)),
        UNFOLDED,
        input_names=["images", "text"],
        output_names=["output0"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"text": {1: "classes"}, "output0": {1: "channels"}},
        do_constant_folding=False,
    )
    onnx.checker.check_model(UNFOLDED)
    original, production = (onnx.load(path).graph for path in (UNFOLDED, GRAPH))
    before, after = parameters(original), parameters(production)
    norms = {
        node.input[0]: node
        for node in original.node
        if node.op_type == "BatchNormalization"
    }
    require(
        len(norms) == 60
        and not any(node.op_type == "BatchNormalization" for node in production.node),
        "BN count",
    )
    folded = deepcopy(adapter)
    rows = []
    state = adapter.state_dict()
    exported = {}
    for source, target in zip(
        (node for node in original.node if node.op_type == "Conv"),
        (node for node in production.node if node.op_type == "Conv"),
        strict=True,
    ):
        require(
            source.name == target.name and source.attribute == target.attribute,
            source.name,
        )
        name = source.input[1].removesuffix(".weight")
        conv = folded.get_submodule(name)
        norm = norms.pop(source.output[0], None)
        row = dict(conv=name, bn="")
        formula = {}
        for key in list(source.input[1:]) + (list(norm.input[1:]) if norm else []):
            np.testing.assert_array_equal(state[key].numpy(), before[key])
        if norm:
            row["bn"] = norm.input[1].removesuffix(".weight")
            batch = folded.get_submodule(row["bn"])
            epsilon = next(attr.f for attr in norm.attribute if attr.name == "epsilon")
            require(np.float32(batch.eps) == epsilon, name)
            scale = (
                batch.weight.double() / (batch.running_var.double() + batch.eps).sqrt()
            )
            bias = conv.bias.double() if conv.bias is not None else 0
            formula["weight"] = conv.weight.double() * scale[:, None, None, None]
            formula["bias"] = (
                bias - batch.running_mean.double()
            ) * scale + batch.bias.double()
            conv = torch.nn.utils.fuse_conv_bn_eval(conv, batch)
            folded.set_submodule(name, conv)
            folded.set_submodule(row["bn"], torch.nn.Identity())
        for key, tensor in zip(target.input[1:], conv.parameters(), strict=True):
            field = "bias" if tensor.ndim == 1 else "weight"
            actual = after[key]
            expected = tensor.detach().numpy()
            require(
                actual.shape == expected.shape and actual.dtype == expected.dtype, key
            )
            reference = formula[field].detach().numpy() if norm else expected
            row[field + "_torch_ref"] = float(abs(expected - reference).max())
            row[field + "_onnx_ref"] = float(abs(actual - reference).max())
            row[field] = float(abs(actual - expected).max())
            row[field + "_changed"] = int(np.count_nonzero(actual != expected))
            row[field + "_torch"] = hashed(expected)
            row[field + "_onnx"] = hashed(actual)
            exported[name + "." + field] = torch.from_numpy(actual.copy())
        rows.append(row)
    require(not norms and len(rows) == 64, "Incomplete parameter audit")
    bridge = deepcopy(folded)
    bridge.load_state_dict({**bridge.state_dict(), **exported})
    return folded, bridge, rows


def unoptimized(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def run():
    guard()
    info = dict(device=device())
    for path, expected in {
        GRAPH: "f4d0d713382ab9946caba389178305ff6347fc27442f9d366d5241008e763d81",
        ARCHIVE: "efc60cd2cf4ff0bd989435954671f86af6ab57b4b41a66ca5c4a5817ac323d5c",
        "yoloe-80.npy": "3b1f82a2d976d251e8269fc4ac0790e8de52e0dec5b930958fd39d52e1f4a344",
        "yoloe-v8s-seg.pt": "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536",
        "instances_val2017.json": "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    }.items():
        require(digest(path) == expected, path)
    output = Path("drift")
    output.mkdir()
    Path("raw").mkdir()
    archive = np.load(ARCHIVE)
    text = np.load("yoloe-80.npy")
    net = YOLOE("yoloe-v8s-seg.pt").model.float().cpu().eval()
    adapter = OpenHead("yoloe").eval()
    folded, bridge, rows = bridges(adapter)
    table(output / "parameters.csv", rows)
    info["unfolded"] = digest(UNFOLDED)
    info["placement"] = placement(
        GRAPH, dict(images=archive["image"], text=archive["text"])
    )
    sessions = dict(
        unfold=unoptimized(UNFOLDED),
        plain=unoptimized(GRAPH),
        cpu=session(GRAPH, False),
        cuda=session(GRAPH, True),
    )
    info["provider"] = sessions["cuda"].get_provider_options()["CUDAExecutionProvider"]
    hashes = []
    for item, record in samples():
        guard()
        image = load_image(item)
        one = record["case"] == "one"
        prompt = archive["text"] if one else text
        if one:
            np.testing.assert_array_equal(image, archive["image"])
        pixels, words = torch.from_numpy(image), torch.from_numpy(prompt)
        (det, _), _ = net.predict(pixels, tpe=words)
        values = dict(native=det[0, : 4 + prompt.shape[1]].numpy())
        for name, model in dict(adapter=adapter, folded=folded, bridge=bridge).items():
            values[name] = model(pixels, words)[0].numpy()
        for name, runtime in sessions.items():
            values[name] = runtime.run(None, dict(images=image, text=prompt))[0][0]
        if one:
            for name, key in (("native", "native"), ("cuda", "exported")):
                np.testing.assert_array_equal(values[name], archive[key])
        require(hashed(values["cuda"]) == record["output"], "CUDA replay")
        for part, key in ((slice(4), "box"), (slice(4, None), "score")):
            require(
                float(abs(values["native"][part] - values["cuda"][part]).max())
                == float(record[key]),
                key,
            )
        stem = f"{item['id']}-{record['case']}"
        np.savez(f"raw/{stem}.npz", **values)
        hashes.append(
            dict(sample=stem, **{name: hashed(value) for name, value in values.items()})
        )
        print(stem, flush=True)
    guard()
    table(output / "hashes.csv", hashes)
    write_json(output / "run.json", info)
    review(output)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.no_grad():
        run()
