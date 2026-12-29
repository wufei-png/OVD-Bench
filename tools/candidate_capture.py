"""Sealed paired acquisition only. Run in the reserved study container."""

import csv
import json
import os
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO

from check_generations import session
from generation_run import device, guard, placement
from open_runtime import ranked_rows
from paired import digest, hashed, load_image, require, write_json
from val_score import evaluate, restored


def verify():
    require(digest("freeze.sha256") == os.environ["STUDY_SEAL"], "Seal changed")
    subprocess.run(["sha256sum", "--quiet", "-c", "freeze.sha256"], check=True)
    guard()
    return device()


def run_bound(net, image, text):
    binding = net.io_binding()
    binding.bind_ortvalue_input("images", image)
    binding.bind_ortvalue_input("text", text)
    for node in net.get_outputs():
        binding.bind_output(node.name, "cuda", 0)
    net.run_with_iobinding(binding)
    binding.synchronize_outputs()
    return binding.copy_outputs_to_cpu()


def check_indices(dense, positions, pairs, ranked):
    require(
        dense.shape == (1, 84, 33600)
        and dense.dtype == np.float32
        and np.isfinite(dense).all(),
        "Dense",
    )
    require(
        positions.shape == pairs.shape == (1, 300)
        and positions.dtype == pairs.dtype == np.int64,
        "Indices",
    )
    pos, idx = positions[0], pairs[0]
    require(len(np.unique(pos)) == len(np.unique(idx)) == 300, "Repeated index")
    require(
        pos.min() >= 0 and pos.max() < 33600 and idx.min() >= 0 and idx.max() < 24000,
        "Range",
    )
    boxes, scores = dense[0, :4], dense[0, 4:]
    require(
        (boxes[2:] >= boxes[:2]).all() and scores.min() >= 0 and scores.max() <= 1,
        "Dense domain",
    )
    best = scores.max(0)
    np.testing.assert_array_equal(best[pos], np.sort(best)[-300:][::-1])
    anchor = pos[idx // 80]
    label = idx % 80
    expected = np.column_stack(
        (boxes[:, anchor].T, scores[label, anchor], label)
    ).astype(np.float32)
    require(hashed(ranked[0]) == hashed(expected), "Gather")
    np.testing.assert_array_equal(
        ranked[0, :, 4], np.sort(scores[:, pos].ravel())[-300:][::-1]
    )
    return dict(
        position_ties=int(np.sum(best == best[pos[-1]])),
        pair_ties=int(np.sum(scores == ranked[0, -1, 4])),
        eligible=int(np.sum(scores >= np.float32(0.001))),
    )


def check_assignments(truth, item, ranked, expected, reference):
    cats = sorted(truth.cats)
    for cut in (0.001, 0.10, 0.15):
        rows = ranked_rows(ranked, 80, cut)
        original = ranked_rows(expected, 80, cut)
        require(hashed(rows) == hashed(original), "Threshold")
        predictions = restored(rows, item, cats)
        require(predictions == restored(original, item, cats), "Restoration")
        metric = evaluate(truth, [item["id"]], cats, predictions)
        actual = {}
        for rec in metric.evalImgs:
            if rec is None:
                continue
            labels = np.where(rec["dtIgnore"], -1, rec["dtMatches"])
            for j, ident in enumerate(rec["dtIds"]):
                actual[metric.cocoDt.anns[ident]["location"]] = tuple(labels[[0, 5], j])
        target = {r: (a, b) for _, r, a, b in reference if r < len(rows)}
        require(actual == target, "COCO assignment")


def capture():
    identity = verify()
    manifest = json.loads(Path("manifest.json").read_text())
    with open("sample.csv") as stream:
        sample = list(csv.DictReader(stream))
    require(len(sample) == len(set(r["image"] for r in sample)) == 752, "Frame")
    sample.sort(
        key=lambda r: (r["parity"] != "1", int(r["target_gt"]) == 0, int(r["position"]))
    )
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    with np.load("reference.npz") as archive:
        reference = dict(zip(archive["positions"], archive["raw"]))
        ledger = archive["matches"]
    paths = ["yoloe26.onnx", "yoloe26-taps.onnx"]
    text = np.load("yoloe26-80.npy")
    feed = dict(
        images=load_image(manifest["images"][int(sample[0]["position"])]), text=text
    )
    profiles = [placement(path, feed) for path in paths]
    write_json("placement.json", profiles)
    nets = [session(path, True) for path in paths]
    features = ort.OrtValue.ortvalue_from_numpy(text, "cuda", 0)
    folder = Path("dense")
    folder.mkdir()
    hashes = {}
    with open("capture.jsonl", "x") as log:
        for j, row in enumerate(sample):
            guard()
            p = int(row["position"])
            item = manifest["images"][p]
            require(
                str(item["id"]) == row["image"] and (j < 64) == (row["parity"] == "1"),
                "Order",
            )
            require(
                digest(Path("val2017") / item["file_name"]) == item["jpeg"], "Image"
            )
            image = ort.OrtValue.ortvalue_from_numpy(load_image(item), "cuda", 0)
            first = None
            path = folder / (row["image"] + ".npz")
            for repeat in range(2 if j < 64 else 1):
                (prod,) = run_bound(nets[0], image, features)
                ranked, dense, positions, pairs = run_bound(nets[1], image, features)
                try:
                    signatures = [
                        hashed(x) for x in (prod, ranked, dense, positions, pairs)
                    ]
                    require(
                        signatures[0] == signatures[1] == hashed(reference[p]),
                        "Ranked parity",
                    )
                    require(first is None or signatures == first, "Repeatability")
                    info = check_indices(dense, positions, pairs, ranked)
                    with redirect_stdout(None):
                        check_assignments(
                            truth,
                            item,
                            prod,
                            reference[p][None],
                            ledger[ledger[:, 0] == p],
                        )
                except Exception:
                    np.savez(
                        "failure.npz",
                        prod=prod,
                        ranked=ranked,
                        dense=dense,
                        positions=positions,
                        pairs=pairs,
                    )
                    print("Failed image", item["id"], flush=True)
                    raise
                if first is None:
                    np.savez(
                        path,
                        dense=dense[0],
                        positions=positions[0],
                        pairs=pairs[0],
                        ranked=prod[0],
                    )
                    first = signatures
            hashes[path.name] = digest(path)
            print(
                json.dumps(
                    dict(image=item["id"], repeat=repeat + 1, hashes=first, **info)
                ),
                file=log,
                flush=True,
            )
            if j == 63:
                guard()
                require(device() == identity, "Parity allocation")
                print("Parity 64 passed", flush=True)
            if (j + 1) % 50 == 0:
                print("Collected", j + 1, flush=True)
    require(verify() == identity, "Allocation changed")
    write_json(
        "complete.json",
        dict(
            seal=os.environ["STUDY_SEAL"],
            dense=hashes,
            log=digest("capture.jsonl"),
            placement=digest("placement.json"),
        ),
    )


if __name__ == "__main__":
    capture()
