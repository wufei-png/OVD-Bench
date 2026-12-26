"""Reconcile the frozen assignment and exercise one A1 image on CPU."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from attention import BLOCKS
from mask_export import SUBSETS, add_mask, block_masks
from padding_study import (
    CHANNEL_IDS,
    active_rows,
    diagnostic_images,
    inherited_effect,
    local_effect,
    observe,
)
from paired import assignment, digest, hashed, load_image, require
from paired_cross import CASES, GROUP, PUBLIC, ledger


def preflight(run, models):
    require(digest(run / "identity.json") == digest(PUBLIC / "identity.json"), run)
    identity = json.loads((run / "identity.json").read_text())
    for name in ("world.onnx", "world-mask.onnx", "world.npy"):
        require(digest(models / name) == identity["artifacts"][name], name)
    images = assignment(run)
    sample = diagnostic_images(images)
    left, right = [ledger(run, GROUP + "-" + case)[0] for case in CASES]
    require(len(left) == 10777 and np.array_equal(left[:, :3], right[:, :3]), "A1 keys")
    before, after = left[:, 3:] >= 0, right[:, 3:] >= 0
    require((before & ~after).sum(0).tolist() == [51, 49], "A1 losses")
    require((after & ~before).sum(0).tolist() == [45, 41], "A1 gains")
    events = set(left[(before != after).any(axis=1), 0])
    selected = [
        item for index, item in enumerate(images) if index < 64 or item["id"] in events
    ]
    require(len(events) == 133 and selected == sample, "Ledger selection")
    print(
        "A1 images",
        len(sample),
        "D64 overlap",
        sorted(events & {item["id"] for item in images[:64]}),
    )

    truth = json.loads(Path("instances_val2017.json").read_text())
    counts = Counter(
        row["category_id"]
        for row in truth["annotations"]
        if not row["iscrowd"] and 0 <= row["area"] <= 1e10
    )
    require(sum(counts[number] for number in CHANNEL_IDS) == 15585, "K=5 eligibility")
    embeddings = np.load(models / "world.npy")
    active = active_rows(embeddings, {row["id"]: row for row in truth["categories"]})
    print(
        "K=5 eligible",
        [counts[number] for number in CHANNEL_IDS],
        "active SHA-256",
        hashed(active),
    )
    text = np.zeros_like(embeddings)
    text[:, :1] = embeddings[:, :1]
    print("CPU image", sample[0]["id"])
    return dict(images=load_image(sample[0]), text=text)


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )


def smoke(models, inputs):
    shared = add_mask(onnx.load(models / "world.onnx"))
    require(
        hashlib.sha256(shared.SerializeToString()).hexdigest()
        == digest(models / "world-mask.onnx"),
        "Shared export",
    )
    original = session(shared)
    endpoints = {}
    for subset in ("0000", "1111"):
        keep = block_masks(1, subset)["keep_12"]
        endpoints[subset] = hashed(original.run(None, dict(**inputs, keep=keep))[0])
    require(endpoints["0000"] != endpoints["1111"], "Inert A1 fixture")
    model = add_mask(onnx.load(models / "world.onnx"), independent=True)
    print("Independent SHA-256", hashlib.sha256(model.SerializeToString()).hexdigest())
    ordinary = session(model)
    signatures = {}
    for subset in SUBSETS:
        raw = ordinary.run(None, {**inputs, **block_masks(1, subset)})[0]
        require(raw.shape == (1, 84, 33600) and np.isfinite(raw).all(), subset)
        signatures[subset] = hashed(raw)
        if subset in endpoints:
            require(signatures[subset] == endpoints[subset], f"Shared parity {subset}")
    traced = session(observe(model))
    probes = {}
    for subset in SUBSETS:
        raw, *features = traced.run(None, {**inputs, **block_masks(1, subset)})
        require(hashed(raw) == signatures[subset], f"Probe parity {subset}")
        probes[subset] = features
    print("CPU shared endpoints 2/2, probe parity 16/16")
    for pos, block in enumerate(BLOCKS):
        section = slice(4 * pos, 4 * pos + 4)
        wins = []
        for subset in SUBSETS:
            if subset[pos] == "0":
                other = subset[:pos] + "1" + subset[pos + 1 :]
                effect = local_effect(
                    probes[subset][section], probes[other][section], 1
                )
                wins.append(effect["wins"])
        print("Block", block, "strict wins across matched edges", wins)
        for upstream in range(pos):
            toggle = SUBSETS[8 >> upstream]
            inherited = inherited_effect(
                probes["0000"][section], probes[toggle][section], 1
            )
            print(BLOCKS[upstream], "to masked", block, inherited)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    smoke(args.models, preflight(args.run, args.models))
