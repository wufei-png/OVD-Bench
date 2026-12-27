"""Trace only three existing K80 score peaks. No acceptance or timing path."""

import csv
import json
from pathlib import Path

import numpy as np
import onnx

from check_generations import MANIFEST, session
from generation_run import device, guard
from paired import digest, hashed, load_image, require, write_json

SAMPLES = (323496, 301421, 211674)
GRAPH = "yoloe26-probe.onnx"
ARCHIVE = "first-yoloe26-score.npz"


def instrument(head):
    model = onnx.load(GRAPH)
    graph = model.graph
    params = {
        entry.name: onnx.numpy_helper.to_array(entry) for entry in graph.initializer
    }
    nodes = {node.name: node for node in graph.node}
    prefix = "/model.23/one2one_cv4.1/"
    contrast = head.one2one_cv4[1]
    require(nodes[prefix + "Einsum"].attribute[0].s == b"bchw,bkc->bkhw", "Projection")
    for operation, tensor in (("Exp", contrast.logit_scale), ("Add", contrast.bias)):
        np.testing.assert_array_equal(
            params[nodes[prefix + operation].input[-1]], tensor.numpy()
        )
    project = [
        node
        for node in graph.node
        if node.name.startswith("/model.23/one2one_cv3.1/") and node.op_type == "Conv"
    ]
    require(
        len(project) == 5
        and project[-1].output[0] == nodes[prefix + "Einsum"].input[0],
        "Visual path",
    )
    taps = dict(
        neck=project[0].input[0],
        visual=project[-1].output[0],
        reprta=nodes["/reprta/Add"].output[0],
        text=nodes[prefix + "Einsum"].input[1],
        logits=nodes["/model.23/Sigmoid"].input[0],
    )
    for name in taps.values():
        graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
    return model.SerializeToString(), list(taps)


def trace():
    import torch
    from ultralytics import YOLOE

    guard()
    print(device(), flush=True)
    for path, expected in {
        GRAPH: "661403eb59dd8a78e8bfe5d27a2a6c6359bff01d85d939a37ca6eac2b31209a9",
        ARCHIVE: "f508c9ad9828c340e3e2358db694b2b595a5228333bef7e6aa0894f3e331558a",
        "yoloe26-80.npy": "a45ccb4c4aaf61bbee0f09e5893cb85a9720c5096faa1301e8afe2fd420e45a1",
        "cases.csv": "c4993a6074209e513d69e8510233002f6e11de5e068c300740028679b655399c",
        "manifest.json": MANIFEST,
    }.items():
        require(digest(path) == expected, path)
    with open("cases.csv") as source:
        cases = {
            int(row["image"]): row
            for row in csv.DictReader(source)
            if row["tag"] == "yoloe26" and row["case"] == "all"
        }
    items = {
        item["id"]: item
        for item in json.loads(Path("manifest.json").read_text())["images"]
    }
    saved = np.load(ARCHIVE)
    text = np.load("yoloe26-80.npy")
    np.testing.assert_array_equal(text, saved["text"])
    words = torch.from_numpy(text)
    net = YOLOE("yoloe-26s-seg.pt").model.float().cpu().eval()
    head = net.model[-1]
    require(
        head.end2end and not head.is_fused and head.stride.tolist() == [8, 16, 32],
        "Head",
    )
    contrast = head.one2one_cv4[1]
    project = head.one2one_cv3[1]
    graph, taps = instrument(head)
    original = session(GRAPH, True)
    traced = session(graph, True)
    output = Path("trace")
    output.mkdir()
    write_json(
        output / "head.json",
        dict(
            log_scale=contrast.logit_scale.item(),
            bias=contrast.bias.item(),
            graph=hashed(np.frombuffer(graph, np.uint8)),
        ),
    )
    for number in SAMPLES:
        guard()
        case = cases[number]
        anchor = int(case["score_anchor"])
        require(25600 <= anchor < 32000, anchor)
        row, col = divmod(anchor - 25600, 80)
        image = load_image(items[number])
        feed = dict(images=image, text=text)
        ranks, dense = original.run(None, feed)
        require(hashed(ranks) == case["output"], "Archived rank hash")
        ranked, probe, *values = traced.run(None, feed)
        np.testing.assert_array_equal(ranks, ranked)
        np.testing.assert_array_equal(dense, probe)
        stages = dict(zip(taps, values, strict=True))
        (prediction, _), branches = net.predict(torch.from_numpy(image), tpe=words)
        branch = branches["one2one"]
        native = head._inference(branch)[0, :84].numpy()
        logits = branch["scores"][0].numpy()
        neck = branch["feats"][1]
        adapted = head.get_tpe(words)
        projected = project(neck)
        np.testing.assert_array_equal(
            contrast(projected, adapted)[0].reshape(80, -1).numpy(),
            logits[:, 25600:32000],
        )
        if number == 323496:
            for name, value in dict(
                image=image,
                native=native,
                exported=dense[0],
                ranked=ranks,
                native_ranked=prediction[:, :, :6].numpy(),
            ).items():
                np.testing.assert_array_equal(value, saved[name])
        delta = abs(native[4:] - dense[0, 4:])
        require(
            float(delta.max()) == float(case["score"])
            and np.unravel_index(delta.argmax(), delta.shape)
            == (int(case["score_channel"]), anchor),
            "Score peak",
        )
        hybrid = contrast.norm(project(torch.from_numpy(stages["neck"])))
        np.savez(
            output / f"{number}.npz",
            anchor=anchor,
            label=int(case["score_channel"]),
            native=native,
            exported=dense[0],
            native_ranked=prediction[:, :, :6].numpy(),
            ranked=ranks,
            native_logits=logits[:, anchor],
            cuda_logits=stages["logits"][0, :, anchor],
            native_neck=neck.numpy(),
            cuda_neck=stages["neck"],
            native_visual=contrast.norm(projected)[0, :, row, col].numpy(),
            hybrid=hybrid[0, :, row, col].numpy(),
            cuda_visual=stages["visual"][0, :, row, col],
            native_reprta=head.reprta(words)[0].numpy(),
            cuda_reprta=stages["reprta"][0],
            native_text=torch.nn.functional.normalize(adapted, dim=-1)[0].numpy(),
            cuda_text=stages["text"][0],
        )
        print(number, anchor, float(delta.max()), flush=True)
    guard()


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    with torch.inference_mode():
        trace()
