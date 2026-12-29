"""Paired FP32 transfer collector. Inputs are immutable. Each run needs a fresh output."""

import argparse
import base64
import json
import os
import resource
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

from attention import BLOCKS
from paired import digest, hashed, require
from verify import preprocess

GRID = (0.025, 0.05, 0.075, 0.1, 0.55, 1.0)
DIRECTIONS = ("empty", "zero")
STAGES = ("incoming", "active", "maximum", "gate", "feature")
BUDGET = 14980
RADIUS = 0.0001


def pack(array):
    return base64.b64encode(
        zlib.compress(np.ascontiguousarray(array).tobytes(), 1)
    ).decode()


def unpack(value, dtype):
    return np.frombuffer(zlib.decompress(base64.b64decode(value)), dtype=dtype)


def site(block, index):
    return [block, *map(int, index)]


def forecast(taps, endpoint):
    """Use excluded endpoint logits and Mask projected visual channels only."""
    forecast = []
    slots = []
    for i, block in enumerate(BLOCKS):
        logits = taps[4 * i][0]
        active = logits[..., :6].astype(np.float64)
        origin = active.mean(-1)
        slope = logits[..., endpoint] - origin
        gap = active.max(-1) - origin
        ratios = np.full_like(gap, np.inf)
        np.divide(gap, slope, out=ratios, where=slope > 0)
        projected = taps[20 + i][0]
        factor = np.abs(projected).max(1).astype(np.float64) / (
            4 * np.sqrt(projected.shape[1])
        )
        slots.append((block, ratios, slope, gap, factor))
    best = min(x[1].min() for x in slots)
    sites = []
    near = []
    second = np.inf
    if np.isfinite(best):
        for block, ratios, *_ in slots:
            sites.extend(site(block, j) for j in np.argwhere(ratios == best))
            near.extend(site(block, j) for j in np.argwhere(ratios <= best + RADIUS))
            second = min(second, ratios[ratios > best].min(initial=np.inf))
    points = list(GRID)
    if best <= 1:
        points.extend([max(0.0, best - RADIUS), min(1.0, best + RADIUS)])
    for t in points:
        count = 0
        risk = 0.0
        excess = 0.0
        first = None
        for block, ratios, slope, gap, factor in slots:
            wins = ratios < t
            count += int(wins.sum())
            delta = slope * t - gap
            risk = max(risk, float((factor * delta).max()))
            excess = max(excess, float(delta.max()))
            if wins.any() and first is None:
                first = dict(
                    block=block, shape=list(wins.shape), bits=pack(np.packbits(wins))
                )
        forecast.append(dict(t=t, wins=count, risk=risk, excess=excess, first=first))
    return dict(
        t=float(best) if np.isfinite(best) else None,
        sites=sites,
        near=near,
        second=float(second) if np.isfinite(second) else None,
        points=forecast,
    )


def refine(flags, measure):
    """Bisection uses only fixed-grid observations and previously sampled midpoints."""
    if flags[0] or not any(flags):
        return []
    right = flags.index(True)
    lo, hi = (0.0, *GRID)[right - 1 : right + 1]
    result = []
    for _ in range(12):
        t = (lo + hi) / 2
        changed = measure(t)
        result.append(t)
        if changed:
            hi = t
        else:
            lo = t
    return result


def session(path, out, cpu):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.enable_profiling = True
    opts.profile_file_prefix = str(out / path.stem)
    provider = "CUDAExecutionProvider"
    providers = (
        ["CPUExecutionProvider"]
        if cpu
        else [(provider, dict(use_tf32=0, cudnn_conv_algo_search="HEURISTIC"))]
    )
    net = ort.InferenceSession(str(path), opts, providers=providers)
    if not cpu:
        actual = net.get_provider_options()[provider]
        require(
            net.get_providers()[0] == provider
            and actual["use_tf32"] == "0"
            and actual["cudnn_conv_algo_search"] == "HEURISTIC",
            actual,
        )
    return net


def profile(net, cpu):
    path = Path(net.end_profiling())
    placement = {
        event["name"]: event["args"]["provider"]
        for event in json.loads(path.read_text())
        if event.get("args", {}).get("provider")
    }
    require(
        set(placement.values())
        == {"CPUExecutionProvider" if cpu else "CUDAExecutionProvider"},
        set(placement.values()),
    )
    return len(placement)


def layer(taps, i, masked, previous):
    logits, maximum, gate, feature = taps[4 * i : 4 * i + 4]
    active = logits[..., :6].copy()
    spare = logits[..., 6:].max(-1)
    top = active.max(-1)
    require(
        np.array_equal(maximum, top if masked else np.maximum(top, spare)),
        "effective max",
    )
    values = (taps[16 + i], active, maximum, gate, feature)
    delta = spare - top
    wins = delta > 0
    result = dict(
        wins=int(wins.sum()), ties=int((delta == 0).sum()), excess=float(delta.max())
    )
    if masked:
        # Own these arrays independently of ORT's output allocator.
        return result, tuple(x.copy() for x in values)
    result["changed"] = [
        name
        for name, x, y in zip(STAGES, values, previous, strict=True)
        if not np.array_equal(x.view(np.uint32), y.view(np.uint32))
    ]
    result["shift"] = [
        float(np.abs(x - y).max())
        for x, y in zip(values[2:], previous[2:], strict=True)
    ]
    return result, wins


def infer(nets, image, text, reference):
    masked = reference is None
    feed = dict(
        images=image,
        text=text,
        keep=(np.arange(80) < (6 if masked else 80)).reshape(1, 1, 1, 1, 80),
    )
    start = time.monotonic()
    raw = nets[0].run(None, feed)[0]
    middle = time.monotonic()
    other, *taps = nets[1].run(None, feed)
    end = time.monotonic()
    require(
        raw.shape == (1, 84, 33600)
        and raw.dtype == np.float32
        and np.array_equal(raw.view(np.uint32), other.view(np.uint32)),
        "ordinary/tap parity",
    )
    require(
        len(taps) == 24 and all(np.isfinite(x).all() for x in (raw, *taps)),
        "invalid tensor",
    )
    planes = raw[0, :10].copy()
    labels = planes[4:].argmax(0)
    scores = planes[4:].max(0)
    accept = scores >= np.float32(0.15)
    record = dict(
        text=hashed(text),
        scores=hashed(planes[4:]),
        boxes=hashed(planes[:4]),
        winners=hashed(labels),
        members=hashed(np.stack((np.flatnonzero(accept), labels[accept]))),
        seconds=[middle - start, end - middle],
        layers=[],
        first=None,
    )
    saved = []
    for i, block in enumerate(BLOCKS):
        row, data = layer(taps, i, masked, None if masked else reference[0][i])
        record["layers"].append(row)
        if masked:
            saved.append(data)
        elif record["first"] is None:
            require(
                not {"incoming", "active"}.intersection(row["changed"]),
                "upstream drift",
            )
            if row["shift"][0] > 0:
                require(row["wins"] > 0, "missing direct win")
                record["first"] = dict(
                    block=block,
                    shape=list(data.shape[1:]),
                    bits=pack(np.packbits(data)),
                )
            else:
                require(
                    not row["wins"] and not row["shift"][1] and not row["shift"][2],
                    "unexplained propagation",
                )
    if masked:
        record["plans"] = {
            name: forecast(taps, 6 + j) for j, name in enumerate(DIRECTIONS)
        }
        record["margin"] = -float(np.abs(scores - np.float32(0.15)).min())
        record["planes"] = pack(planes)
        return record, (saved, planes)
    baseline = reference[1]
    if record["first"] is None:
        require(
            np.array_equal(planes.view(np.uint32), baseline.view(np.uint32)), "bypass"
        )
    union = accept | (baseline[4:].max(0) >= np.float32(0.15))
    record["indices"] = pack(np.flatnonzero(union).astype(np.int32))
    record["planes"] = pack(planes[:, union])
    return record, None


def write(stream, record):
    print(
        json.dumps(record, separators=(",", ":"), allow_nan=False),
        file=stream,
        flush=True,
    )


def treat(nets, image, bank, ref, plans, stream, identity):
    text = np.zeros((1, 80, 512), np.float32)
    text[0, :6] = bank[:6]
    mean = bank[:6].mean(0, dtype=np.float64)
    seen = {}

    def call(direction, kind, t, fill):
        text[0, 6:] = fill
        key = hashed(text)
        if key in seen:
            changed = seen[key]
            record = dict(text=key, duplicate=True)
        else:
            try:
                record, _ = infer(nets, image, text, ref)
            except Exception as error:
                write(
                    stream,
                    dict(
                        **identity,
                        direction=direction,
                        kind=kind,
                        t=t,
                        text=key,
                        error=str(error),
                    ),
                )
                raise
            changed = record["first"] is not None
            seen[key] = changed
        write(stream, dict(**identity, direction=direction, kind=kind, t=t, **record))
        return changed

    call("control", "repeat", None, bank[0])
    origin = call("control", "mean", 0.0, mean)
    for j, name in enumerate(DIRECTIONS):
        delta = (bank[6] if j == 0 else 0.0) - mean

        def measure(t, kind="mid"):
            return call(name, kind, t, mean + t * delta)

        flags = [origin]
        for index, p in enumerate(plans[name]["points"]):
            kind = (
                "fixed"
                if index < len(GRID)
                else ("low" if index == len(GRID) else "high")
            )
            changed = measure(p["t"], kind)
            if kind == "fixed":
                flags.append(changed)
        refine(flags, measure)


def telemetry():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,driver_version",
            "--format=csv,noheader",
        ],
        # The study Python uses its own loader and glibc. The driver utility
        # must resolve its libraries through the container's system loader.
        env={k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"},
        text=True,
    ).splitlines()
    require(len(result) == 1 and "T4" in result[0], result)
    return dict(
        gpu=result[0], rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )


def collect(folder, out, cpu):
    start = time.monotonic()
    out.mkdir()
    for name, sha in json.loads((folder / "inputs.json").read_text()).items():
        require(digest(folder / name) == sha, name)
    items = json.loads((folder / "voc.json").read_text())["images"]
    require(len(items) == 256 and ort.__version__ == "1.20.2", "runtime")
    if cpu:
        items = items[:1]
    else:
        print("device", telemetry())
    bank = np.load(folder / "bank.npy")
    text = np.zeros((1, 80, 512), np.float32)
    text[0, :7] = bank
    nets = {
        key: [
            session(folder / (key + suffix + ".onnx"), out, cpu)
            for suffix in ("", "-tap")
        ]
        for key in ("s", "m")
    }
    print("init", time.monotonic() - start)

    def load(item):
        path = folder / (item["id"] + ".jpg")
        image = np.ascontiguousarray(preprocess(path))
        require(
            digest(path) == item["jpeg"] and hashed(image) == item["tensor"], item["id"]
        )
        return image

    refs = {}
    seal = out / "mask.jsonl"
    with seal.open("x") as stream:
        for i, item in enumerate(items):
            image = load(item)
            for key, pair in nets.items():
                record, ref = infer(pair, image, text, None)
                if i == 0:
                    print("placement", key, [profile(net, cpu) for net in pair])
                refs[key, i] = ref, record["plans"]
                write(stream, dict(model=key, image=item["id"], **record))
            if i % 16 == 0:
                print("reference", i + 1, time.monotonic() - start)
    seal.chmod(0o444)
    sha = digest(seal)
    (out / "seal").write_text(sha + "\n")
    print("SEALED", sha, time.time(), flush=True)
    if not cpu:
        # The independent host must record this digest before unmasking.
        for _ in range(300):
            receipt = out / "receipt"
            if receipt.exists() and receipt.read_text().strip() == sha:
                break
            time.sleep(1)
        else:
            raise ValueError("Missing receipt")
    require(digest(seal) == sha, "seal drift")
    treatment = time.monotonic()
    with (out / "admit.jsonl").open("x") as stream:
        for i, item in enumerate(items):
            image = load(item)
            for key, pair in nets.items():
                ref, plans = refs.pop((key, i))
                print("case", i, item["id"], key, flush=True)
                treat(
                    pair,
                    image,
                    bank,
                    ref,
                    plans,
                    stream,
                    dict(model=key, image=item["id"]),
                )
            now = time.monotonic()
            if not cpu and (i + 1) % 8 == 0:
                projected = treatment - start + (now - treatment) * 256 / (i + 1)
                size = seal.stat().st_size + stream.tell() * 256 / (i + 1)
                print(
                    "budget",
                    i + 1,
                    now - start,
                    projected,
                    size,
                    telemetry(),
                    flush=True,
                )
                require(projected <= BUDGET and size < 29 * 2**30, "projected budget")
            require(now - start < BUDGET, "time")
    print(
        "complete", digest(seal), digest(out / "admit.jsonl"), time.monotonic() - start
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    collect(args.folder, args.out, args.cpu)
