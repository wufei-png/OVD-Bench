"""Prospective FP32 CPU development pilot. Run from the repository root."""

import argparse
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
from pycocotools.coco import COCO

from attention import BLOCKS
from padding_check import session
from padding_study import CHANNEL_IDS, active_rows, observe
from paired import ROOT, digest, hashed, load_image, replay, require
from postprocess import nms
from val_score import Pool, restored

FIXED = (0.01, 0.1, 1.0)
RADIUS = 0.0001
BLANK = "fb6241d5bf71bdbff6e0478375a34303b92e3a9872f4a83f92003d349b2f124f"


def crossing(logits, k, endpoint):
    """Mask-only affine surrogate. Locations are (block, head, y, x)."""
    best = np.inf
    sites = []
    for block, values in zip(BLOCKS, logits, strict=True):
        active = values[..., :k].astype(np.float64)
        start = active.mean(-1)
        slope = values[..., endpoint] - start
        ratio = np.full_like(start, np.inf)
        np.divide(active.max(-1) - start, slope, out=ratio, where=slope > 0)
        local = ratio.min()
        if np.isfinite(local) and local <= best:
            if local < best:
                sites = []
                best = local
            sites.extend(
                [[block, *index] for index in np.argwhere(ratio == best).tolist()]
            )
    return dict(t=float(best) if sites else None, sites=sites)


def points(t):
    tests = dict(zip(("p01", "p10", "end"), FIXED, strict=True))
    if t is not None and 0 <= t <= 1:
        tests.update(low=max(0, t - RADIUS), high=min(1, t + RADIUS))
    return tests


def infer(sessions, image, text, mask):
    keep = (np.arange(80) < (5 if mask else 80)).reshape(1, 1, 1, 1, 80)
    feed = dict(images=image, text=text, keep=keep)
    start = perf_counter()
    raw = sessions[0].run(None, feed)[0]
    middle = perf_counter()
    tapped, *values = sessions[1].run(None, feed)
    end = perf_counter()
    require(raw.shape == (1, 84, 33600) and hashed(raw) == hashed(tapped), "Parity")
    require(all(np.isfinite(x).all() for x in (raw, *values)), "Nonfinite")
    return raw[0, :9], values, [middle - start, end - middle]


def summarize(planes, taps, item, truth):
    labels = planes[4:].argmax(0)
    rows = replay(np.vstack((planes[:4], planes[4:].max(0))), labels)
    kept = nms(rows)
    number = item["id"]
    pool = Pool(truth, [number], sorted(CHANNEL_IDS))
    with redirect_stdout(io.StringIO()):
        pool.add([number], restored(kept, item, CHANNEL_IDS))
    blocks = []
    for i, block in enumerate(BLOCKS):
        logits, maximum, sigmoid, feature = taps[4 * i : 4 * i + 4]
        excess = logits[..., 5:].max(-1) - logits[..., :5].max(-1)
        blocks.append(
            dict(
                block=block,
                visual=hashed(taps[16 + i]),
                active=hashed(logits[..., :5]),
                maximum=hashed(maximum),
                sigmoid=hashed(sigmoid),
                feature=hashed(feature),
                wins=int((excess > 0).sum()),
                excess=float(excess.max()),
            )
        )
    return dict(
        blocks=blocks,
        scores=hashed(planes[4:]),
        boxes=hashed(planes[:4]),
        winners=hashed(labels),
        members=hashed(rows[:, :2]),
        rank=hashed(rows[np.argsort(-rows[:, 2], kind="stable"), :2]),
        kept=hashed(kept[:, :2]),
        records=hashed(kept),
        gt={str(key[-1]): value for key, value in pool.ledger.items()},
        fp=[sum(v[i] for v in pool.false.values()) for i in (0, 1)],
    )


def compare(ref, cur, taps):
    changes = {}
    for key in ("visual", "active", "maximum", "sigmoid", "feature"):
        changes[key] = [
            a["block"]
            for a, b in zip(ref["blocks"], cur["blocks"], strict=True)
            if a[key] != b[key]
        ]
    sites = []
    if changes["maximum"]:
        i = BLOCKS.index(changes["maximum"][0])
        logits = taps[4 * i][0]
        sites = np.argwhere(logits[..., 5:].max(-1) > logits[..., :5].max(-1)).tolist()
    return dict(
        changes=changes,
        first_sites=sites,
        output=[key for key in ref if key != "blocks" and ref[key] != cur[key]],
    )


def run(inputs, models, blank, out):
    out.mkdir(parents=True)
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    os.chdir(inputs)
    require(digest("manifest.json") == identity["manifest"], "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    require(digest("instances_val2017.json") == manifest["annotations"], "GT")
    for name in ("world-mask.onnx", "world.npy"):
        require(digest(models / name) == identity["artifacts"][name], name)
    require(digest(blank) == BLANK, "Blank")
    truth = COCO("instances_val2017.json")
    active = active_rows(np.load(models / "world.npy"), truth.cats)
    mean = active[0].mean(0, dtype=np.float64)
    ends = dict(empty=np.load(blank)["embeddings"][0], zero=np.zeros(512, np.float32))
    text = np.empty((1, 80, 512), np.float32)
    text[:, :5], text[:, 5:], text[:, 5] = active, 0, ends["empty"]
    model = onnx.load(models / "world-mask.onnx")
    ordinary = session(model)
    observe(model)
    for block in BLOCKS:
        node = next(
            n for n in model.graph.node if n.name == f"/model.{block}/attn/Einsum"
        )
        model.graph.output.append(
            onnx.helper.make_tensor_value_info(
                node.input[0], onnx.TensorProto.FLOAT, [None] * 5
            )
        )
    sessions = ordinary, session(model)
    seal = out / "predictions.jsonl"
    times = []
    with seal.open("x") as stream:
        for item in manifest["images"][:32]:
            raw, taps, elapsed = infer(sessions, load_image(item), text, True)
            times.append(elapsed)
            ref = summarize(raw, taps, item, truth)
            plans = {}
            for index, name in enumerate(ends, 5):
                plan = crossing([x[0] for x in taps[:16:4]], 5, index)
                plans[name] = dict(**plan, tests=points(plan["t"]))
            print(json.dumps(dict(id=item["id"], ref=ref, plans=plans)), file=stream)
    seal.chmod(0o444)
    sha = digest(seal)
    (out / "seal").write_text(sha + "\n")
    print("sealed", sha, "reference seconds", np.sum(times, axis=0), flush=True)
    with (out / "observations.jsonl").open("x") as stream:
        for item, line in zip(
            manifest["images"][:32], seal.read_text().splitlines(), strict=True
        ):
            row = json.loads(line)
            require(row["id"] == item["id"], "Order")
            image = load_image(item)
            cases = {"repeat": active[0, 0], "mean": mean}
            for name, plan in row["plans"].items():
                for tag, t in plan["tests"].items():
                    cases[name + "_" + tag] = mean + t * (ends[name] - mean)
            for name, fill in cases.items():
                text[:, 5:] = fill
                raw, taps, elapsed = infer(sessions, image, text, False)
                times.append(elapsed)
                cur = summarize(raw, taps, item, truth)
                delta = compare(row["ref"], cur, taps)
                print(
                    json.dumps(dict(id=item["id"], case=name, **cur, **delta)),
                    file=stream,
                )
            print(item["id"], len(times), np.sum(times, axis=0), flush=True)
    require(digest(seal) == sha, "Seal changed")
    np.savetxt(out / "seconds.csv", times, delimiter=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "models", "blank", "out"):
        parser.add_argument(arg, type=Path)
    run(**{key: path.resolve() for key, path in vars(parser.parse_args()).items()})
