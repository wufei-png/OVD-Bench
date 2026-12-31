"""Sealed endpoint01 discovery only. Run from the staged input directory."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns, thread_time_ns

import numpy as np

from endpoint_path import PUBLIC, TAGS, analyze, calls, history
from endpoint_trace import finish_trace, start_trace


def traced_final(net, workspace, thread=None):
    """Mirror the ORT branches for host envelopes only. No added CUDA fence."""
    from open_runtime import ranked_rows
    from postprocess import nms

    spans = []
    if thread is not None:
        thread.append(thread_time_ns())
    start = perf_counter_ns()

    def mark(name):
        elapsed = perf_counter_ns() - start
        spans.append((spans[-1][1] if spans else 0, elapsed, name))
        if thread is not None:
            thread.append(thread_time_ns())

    net.session.run_with_iobinding(net.io)
    mark("ort")
    net.io.synchronize_outputs()
    mark("sync")
    if net.ranked:
        raw = net.output.numpy()
        mark("numpy")
        rows = ranked_rows(raw, net.active)
        mark("ranked_rows")
    else:
        candidates = workspace.select(net.output, net.active)
        mark("select")
        rows = nms(candidates)
        mark("nms")
    return rows, start, spans


def reference(archive, items, categories):
    from paired import digest, replay, require
    from val_score import restored

    provenance = PUBLIC / "provenance.json"
    require(digest(provenance) == "cd27e3626b63ac85347685ddaed95ed723f23299d1bd01c296ba5a44f796e224",
            "Archive provenance")
    complete = archive / "complete.json"
    require(digest(complete) == json.loads(provenance.read_text())["sha256"]["complete"],
            "Archive seal")
    quality = json.loads(complete.read_text())["quality"]
    expected = {}
    for item in items:
        path = archive / "quality" / f"{item['id']}.npz"
        require(digest(path) == quality[path.name], path)
        with np.load(path) as source:
            for tag in TAGS:
                rows = source[tag]
                count = len(rows) if tag == "yoloe26" else len(replay(source["dense"], source["labels"]))
                expected[tag, item["id"]] = rows, count, restored(rows, item, categories)
    return expected


def check_output(rows, count, result, expected):
    original, candidates, restored = expected
    if (rows.dtype != np.float32 or rows.shape != original.shape
            or not np.isfinite(rows).all() or rows.tobytes() != original.tobytes()
            or count != candidates or result != restored):
        raise ValueError("Archive mismatch")


def collect(folder, mode, items, nets, workspace, texts, categories, expected):
    from backends import upload
    from generation_run import guard
    from paired import hashed, require
    from val_score import restored
    from verify import preprocess

    ids = [item["id"] for item in items]
    with (folder / "calls.jsonl").open("x") as stream:
        for key in calls(mode, ids):
            if key["slot"] == -3:
                guard()
            tag = key["tag"]
            item = items[ids.index(key["image"])]
            net = nets[tag]
            path = Path("val2017") / item["file_name"]
            rows = None
            spans = []
            thread = []
            try:
                cpu_start = process_time_ns()
                arrival = perf_counter_ns()
                host = np.ascontiguousarray(preprocess(path))
                net.bind(texts[tag])
                upload(net.image, host)
                if mode == "aa":
                    start = perf_counter_ns()
                    rows = net.final(workspace)
                    ns = perf_counter_ns() - start
                else:
                    rows, start, spans = traced_final(net, workspace, thread)
                    ns = spans[-1][1]
                result = restored(rows, item, categories)
                caller = perf_counter_ns() - arrival
                cpu = process_time_ns() - cpu_start
                count = len(rows) if net.ranked else workspace.selected_count
                require(hashed(host) == item["tensor"], "Input drift")
                check_output(rows, count, result, expected[tag, item["id"]])
            except Exception:
                (folder / "failure.json").write_text(json.dumps(key))
                np.savez(folder / "failure.npz", rows=[] if rows is None else rows,
                         raw=net.output.numpy())
                raise
            stream.write(json.dumps(dict(key, start_ns=start, thread_ns=thread, ns=ns, caller_ns=caller, cpu_ns=cpu,
                                         spans=spans, candidates=count, final_bytes=rows.nbytes)) + "\n")


def run(mode, folder, archive, aa=None, gpu_trace=False):
    from compare import gpu
    from deployment_run import seal
    from generation_run import device, open_pair, placement
    from paired import digest, load_image, require, write_json
    from path_b import Filter

    identity, frozen = device(), seal()
    if mode == "trace":
        require(aa is not None and analyze(aa) is True, "A/A stability gate")
        baseline = json.loads((aa / "complete.json").read_text())
        require(baseline["device"] == identity and baseline["seal"] == frozen,
                "A/A environment changed")
    else:
        require(not gpu_trace, "A/A must be uninstrumented")
    folder.mkdir()
    inputs = PUBLIC / "inputs.sha256"
    require(digest(inputs) == "a7338ee1aaf7972592b4ae1cfe6e068a8654df4d0acb41d1dc404edec32a48d6",
            "Input list")
    hashes = {name: sha for sha, name in map(str.split, inputs.read_text().splitlines())}
    for name in ("manifest.json", "instances_val2017.json", "filter-80.so",
                 "yoloe.onnx", "yoloe26.onnx", "yoloe-80.npy", "yoloe26-80.npy"):
        require(digest(name) == hashes[name], name)
    items = json.loads(Path("manifest.json").read_text())["images"][:80]
    require([item["id"] for item in items] == history()[:80, 0].tolist(), "Discovery IDs")
    truth = json.loads(Path("instances_val2017.json").read_text())
    categories = sorted(row["id"] for row in truth["categories"])
    del truth
    expected = reference(archive, items, categories)
    host = load_image(items[0])
    texts = {tag: np.load(tag + "-80.npy") for tag in TAGS}
    profiles = {tag: placement(tag + ".onnx", dict(images=host, text=texts[tag]))
                for tag in TAGS}
    require(profiles == json.loads((PUBLIC / "placement.json").read_text()), "Placement")
    nets = open_pair(gpu(host), texts)
    with Filter(80) as workspace:
        tracer = start_trace(folder) if gpu_trace else None
        collect(folder, mode, items, nets, workspace, texts, categories, expected)
        if tracer:
            finish_trace(folder, tracer)
    require(device() == identity and seal() == frozen, "Environment changed")
    write_json(folder / "complete.json", dict(mode=mode, device=identity, seal=frozen, gpu_trace=gpu_trace,
                                             placement=profiles, sha256=digest(folder / "calls.jsonl")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("aa", "trace"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--aa", type=Path)
    parser.add_argument("--gpu-trace", action="store_true")
    args = parser.parse_args()
    run(args.mode, args.folder, args.archive, args.aa, args.gpu_trace)
