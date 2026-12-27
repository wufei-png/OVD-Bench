"""Replay a saved first box failure through the native head and instrumented ONNX."""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from check_generations import BOX_ATOL, MANIFEST, session
from open_setup import MODELS
from paired import digest, hashed, load_image, replay, require, winners
from postprocess import nms
from ultralytics import YOLOE
from vocab_export import OpenHead


def decode(values, stride, anchor, ranked):
    values = values.astype(np.float64)
    if ranked:
        distances = values
    else:
        bins = values.reshape(4, 16)
        weights = np.exp(bins - bins.max(axis=1, keepdims=True))
        distances = weights @ np.arange(16) / weights.sum(axis=1)
    left = anchor - distances[:2]
    right = anchor + distances[2:]
    box = np.r_[left, right] if ranked else np.r_[(left + right) / 2, right - left]
    return distances, box * stride


def failed_locations(folder):
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    runtime = session("yoloe.onnx", True)
    net = YOLOE(MODELS["yoloe"][0]).model.float().cpu().eval()
    text = np.load("yoloe-80.npy")
    for item in manifest["images"][:64]:
        meta = json.loads((folder / f"yoloe-{item['id']}-all.json").read_text())
        if meta["box"] <= BOX_ATOL:
            continue
        image = load_image(item)
        (detection, _), _ = net.predict(
            torch.from_numpy(image), tpe=torch.from_numpy(text)
        )
        native = detection[0, :84].numpy()
        exported = runtime.run(None, dict(images=image, text=text))[0]
        require(hashed(exported) == meta["output"], "Readback drift")
        delta = abs(native[:4] - exported[0, :4])
        require(float(delta.max()) == meta["box"], "Native drift")
        anchors = np.flatnonzero(delta.max(axis=0) > BOX_ATOL)
        result = dict(
            image=item["id"],
            anchors=len(anchors),
            coordinates=int((delta > BOX_ATOL).sum()),
            maximum=float(delta.max()),
            index=int(delta.max(axis=0).argmax()),
        )
        for label, raw in (("native", native), ("exported", exported[0])):
            dense, classes = winners(raw, 80)
            result[label + "_peak"] = float(dense[4, anchors].max())
            for cutoff in (0.15, 0.001):
                rows = replay(dense, classes, cutoff)
                result[f"{label}_{cutoff}_candidates"] = int(
                    np.isin(rows[:, 0], anchors).sum()
                )
                result[f"{label}_{cutoff}_kept"] = int(
                    np.isin(nms(rows)[:, 0], anchors).sum()
                )
        print(json.dumps(result), flush=True)


def trace(path):
    data = np.load(path)
    meta = json.loads(str(data["metadata"]))
    tag = meta["tag"]
    ranked = tag == "yoloe26"
    channel, index = meta["box_index"]
    level = int(index >= 25600) + int(index >= 32000)
    stride = 8 << level
    position = index - (0, 25600, 32000)[level]
    row, col = divmod(position, 1280 // stride)
    anchor = np.array([col, row]) + 0.5
    image, text = data["image"], data["text"]
    net = YOLOE(MODELS[tag][0]).model.float().cpu().eval()
    (_, _), branches = net.predict(torch.from_numpy(image), tpe=torch.from_numpy(text))
    head = net.model[-1]
    branch = branches["one2one"] if ranked else branches
    base = head._inference(branch)[0, : 4 + text.shape[1]].numpy()
    np.testing.assert_array_equal(base, data["native"])
    if not ranked:
        adapter = OpenHead(tag).eval()
        adapter_output = adapter(torch.from_numpy(image), torch.from_numpy(text))
        np.testing.assert_array_equal(adapter_output[0].numpy(), base)
    logits = branch["boxes"][0, :, index].numpy()
    native_dist, native_box = decode(logits, stride, anchor, ranked)
    reference = data["native"][:4, index]
    result = dict(
        image=meta["image"],
        case=meta["case"],
        channel=channel,
        location=index,
        stride=stride,
        anchor=anchor.tolist(),
        native_box=reference.tolist(),
        native_redecode_max=float(abs(reference - native_box).max()),
        native_score=float(base[4:, index].max()),
        native_dist=native_dist.tolist(),
    )
    graph = onnx.load(tag + ("-probe" if ranked else "") + ".onnx")
    prefix = "/model.23" if ranked else "/model.22"
    name = prefix + ("/one2one_cv2" if ranked else "/cv2") + f".{level}/"
    feature = next(
        node.input[0]
        for node in graph.graph.node
        if node.name.startswith(name) and node.op_type == "Conv"
    )
    first_layer = next(
        node.output[0] for node in graph.graph.node if node.op_type == "Conv"
    )
    first_native = net.model[0]
    first_output = first_native.bn(first_native.conv(torch.from_numpy(image))).numpy()
    for tensor in (prefix + "/Concat_output_0", feature, first_layer):
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(tensor, onnx.TensorProto.FLOAT, None)
        )
    for cuda in (False, True):
        runtime = session(graph.SerializeToString(), cuda)
        outputs = runtime.run(None, {"images": image, "text": text})
        raw, all_logits, input_features, first = outputs[-4:]
        if cuda:
            np.testing.assert_array_equal(raw[0], data["exported"])
        else:
            unmodified = session(tag + ("-probe" if ranked else "") + ".onnx", False)
            np.testing.assert_array_equal(
                raw, unmodified.run(None, {"images": image, "text": text})[-1]
            )
        other = all_logits[0, :, index]
        dist, box = decode(other, stride, anchor, ranked)
        observed = raw[0, :4, index]
        features = torch.from_numpy(input_features)
        box_head = head.one2one_cv2 if ranked else head.cv2
        alternate = box_head[level](features)[0, :, row, col].numpy()
        _, hybrid = decode(alternate, stride, anchor, ranked)
        result["cuda" if cuda else "cpu"] = dict(
            first_conv_delta=float(abs(first - first_output).max()),
            box=observed.tolist(),
            score=float(raw[0, 4:, index].max()),
            distances=dist.tolist(),
            logits_max=float(abs(logits - other).max()),
            redecode_max=float(abs(observed - box).max()),
            hybrid=float(hybrid[channel]),
            feature_delta=float(
                abs(input_features - branch["feats"][level].numpy()).max()
            ),
            hybrid_logits_max=float(abs(alternate - other).max()),
            dense_box_max=float(abs(base[:4] - raw[0, :4]).max()),
            dense_score_max=float(abs(base[4:] - raw[0, 4:]).max()),
        )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        for file in sys.argv[1:]:
            if Path(file).is_dir():
                failed_locations(Path(file))
            else:
                trace(Path(file))
