"""Two streamed World-s passes separated by an independently receipted forecast."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from attention import BLOCKS
from boundary_cpu import crossing
from boundary_transfer import pack, profile, session, telemetry, write
from expansion import evaluate
from expansion_inputs import LABELS, PUBLIC
from paired import ROOT, digest, hashed, require, write_json
from verify import preprocess


def inputs(folder, cpu):
    pinned = PUBLIC / ("cpu_inputs.json" if cpu else "inputs.json")
    require(digest(folder / "inputs.json") == digest(pinned), "input manifest")
    for name, sha in json.loads(pinned.read_text()).items():
        require(digest(folder / name) == sha, name)
    manifest = json.loads((folder / "voc.json").read_text())
    items = manifest["images"]
    require(
        manifest["cpu"] == cpu
        and tuple(manifest["words"]) == LABELS
        and len(items) == (64 if cpu else 512),
        "population",
    )
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    require(digest("val_nms.so") == identity["decoder"], "decoder")
    return items


def feed(image, rows, fusion):
    text = np.zeros((1, 80, 512), np.float32)
    text[0, :7] = rows
    keep = (np.arange(80) < 6 + fusion).reshape(1, 1, 1, 1, 80)
    return dict(images=image, text=text, keep=keep)


def inspect_layers(taps, reference):
    first = None
    layers = []
    for i, block in enumerate(BLOCKS):
        logits, maximum, gate, feature = taps[4 * i : 4 * i + 4]
        active = logits[..., :6]
        person = logits[..., 6]
        top = active.max(-1)
        wins = person > top
        expected = top if reference is None else np.maximum(top, person)
        require(np.array_equal(maximum, expected), ("effective maximum", block))
        row = dict(
            incoming=hashed(taps[16 + i]),
            active=hashed(active),
            maximum=hashed(maximum),
            gate=hashed(gate),
            feature=hashed(feature),
            ties=int((person == top).sum()),
            wins=int(wins.sum()),
        )
        if first is None:
            if reference is not None:
                prior = reference["layers"][i]
                keys = ["incoming", "active"]
                if not wins.any():
                    keys.extend(["maximum", "gate", "feature"])
                for k in keys:
                    require(row[k] == prior[k], ("upstream drift", block, k))
            if wins.any():
                first = dict(
                    block=block,
                    shape=list(wins.shape[1:]),
                    bits=pack(np.packbits(wins)),
                )
        layers.append(row)
    result = dict(layers=layers, first=first)
    if reference is None:
        result["ray"] = crossing([taps[i * 4][0] for i in range(4)], 6, 6)
    return result


def call(net, feed_dict):
    start = time.monotonic()
    outputs = net.run(None, feed_dict)
    elapsed = time.monotonic() - start
    raw = outputs[0]
    require(
        raw.shape == (1, 84, 33600)
        and all(x.dtype == np.float32 and np.isfinite(x).all() for x in outputs),
        "invalid output",
    )
    return outputs, elapsed


def measure(nets, image, bank, control, ref):
    fusion = int(ref is not None)
    args = feed(image, bank, fusion)
    times = {}
    if not fusion:
        (baseline,), times["control"] = call(nets[0], feed(image, control, 0))
    (raw,), times["ordinary"] = call(nets[0], args)
    (other, *taps), times["probe"] = call(nets[1], args)
    require(len(taps) == 24 and hashed(raw) == hashed(other), "probe parity")
    planes = raw[0, :11].copy()
    result = inspect_layers(taps, ref)
    result.update(
        text=hashed(args["text"]),
        mask=hashed(args["keep"]),
        raw=hashed(raw),
        planes=hashed(planes),
        seconds=times,
    )
    if not fusion:
        result["control"] = hashed(baseline[0, :10])
        require(result["control"] == hashed(planes[:10]), "00 parity")
    else:
        require(result["text"] == ref["text"], "text drift")
        if result["first"] is None:
            require(result["raw"] == ref["raw"], "fusion bypass")
    return result, planes


def verify_seal(out, sha, cpu):
    if not cpu:
        receipt = out / "receipt"
        for _ in range(300):
            if receipt.exists():
                require(receipt.read_text().strip() == sha, "receipt")
                break
            time.sleep(1)
        else:
            raise ValueError("missing receipt")
    require(digest(out / "forecast.jsonl") == sha, "seal drift")


def collect(folder, out, cpu):
    start = time.monotonic()
    out.mkdir()
    items = inputs(folder, cpu)
    require(ort.__version__ == "1.20.2", "runtime")
    if not cpu:
        print("device", telemetry(), flush=True)
    bank, control = [np.load(folder / name) for name in ("bank.npy", "control.npy")]
    nets = [session(folder / name, out, cpu) for name in ("s.onnx", "s-tap.onnx")]
    print("init", time.monotonic() - start, flush=True)
    sealed = out / "forecast.jsonl"
    evidence = dict(inputs=digest(folder / "inputs.json"), cpu=cpu)
    for fusion, path in enumerate((sealed, out / "observed.jsonl")):
        if fusion:
            verify_seal(out, evidence[sealed.name], cpu)
            with sealed.open() as stream:
                references = [json.loads(line) for line in stream]
        else:
            references = [None] * len(items)
        phase = time.monotonic()
        with path.open("x") as stream:
            for i, (item, ref) in enumerate(zip(items, references, strict=True), 1):
                name = item["id"]
                require(ref is None or ref["image"] == name, "order")
                jpg = folder / (name + ".jpg")
                image = np.ascontiguousarray(preprocess(jpg))
                require(
                    digest(jpg) == item["jpeg"] and hashed(image) == item["tensor"],
                    name,
                )
                record, planes = measure(nets, image, bank, control, ref)
                if i == 1 and not fusion:
                    evidence["placement"] = [profile(net, cpu) for net in nets]
                dense = out / f"{fusion}-{name}.npy"
                np.save(dense, planes)
                dense.chmod(0o444)
                write(
                    stream, dict(image=name, **record, **evaluate(planes, item, fusion))
                )
                if i % 8 == 0:
                    now = time.monotonic()
                    estimate = (phase - start) + (now - phase) * len(items) / i * (
                        2 - fusion
                    )
                    size = (dense.stat().st_size + stream.tell() / i) * len(items) * 2
                    print(
                        "budget",
                        fusion,
                        i,
                        now - start,
                        estimate,
                        size,
                        {} if cpu else telemetry(),
                        flush=True,
                    )
                    if not cpu:
                        require(
                            estimate <= 1800 and size <= 8 * 2**30, "projected cost"
                        )
        path.chmod(0o444)
        evidence[path.name] = digest(path)
        if not fusion:
            (out / "seal").write_text(evidence[path.name] + "\n")
            print("SEALED", evidence[path.name], time.time(), flush=True)
    verify_seal(out, evidence[sealed.name], cpu)
    evidence.update(
        seconds=time.monotonic() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write_json(out / "evidence.json", evidence)
    print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    collect(**vars(parser.parse_args()))
