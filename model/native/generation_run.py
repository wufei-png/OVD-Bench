"""Gate the single-L4 paired study on native, exported and bound D64 checks."""

import argparse
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from check_generations import MANIFEST, check
from open_runtime import Runtime
from paired import digest, hashed, load_image, replay, require, winners, write_json
from path_b import Filter
from postprocess import nms

TAGS = ("yoloe", "yoloe26")
CASES = ("one", "five", "reverse", "edit", "restore", "all")


def schedule():
    for repeat in range(2):
        for block in range(125):
            order = TAGS[::-1] if (block + repeat) % 2 else TAGS
            for tag in order:
                yield repeat, block, tag


def verify_records(records, items):
    expected = {
        (tag, item["id"], name) for tag in TAGS for item in items for name in CASES
    }
    actual = {(row["tag"], row["image"], row["case"]) for row in records}
    require(actual == expected and len(records) == len(expected), "D64 coverage")
    return Counter(reason for row in records for reason in row["failures"])


def device():
    require(os.getenv("NVIDIA_TF32_OVERRIDE") == "0", "TF32 override")
    require(ort.__version__ == "1.20.2", ort.__version__)
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    require(
        "\n" not in output
        and "NVIDIA L4" in output
        and output.split(",")[0] == os.environ["STUDY_UUID"],
        output,
    )
    return output


def guard():
    require(not Path("overlap").exists(), "Device isolation lost")
    require(shutil.disk_usage(".").free > 10 * 2**30, "Disk headroom")


def placement(path, feed):
    from check_generations import session

    net = session(path, True, profile=True)
    net.run(None, feed)
    events = json.loads(Path(net.end_profiling()).read_text())
    nodes = [event["args"] for event in events if event.get("args", {}).get("provider")]
    gpu = Counter(
        node["op_name"] for node in nodes if node["provider"] == "CUDAExecutionProvider"
    )
    cpu = Counter(
        node["op_name"] for node in nodes if node["provider"] != "CUDAExecutionProvider"
    )
    print(path, "CUDA", gpu, "CPU", cpu, flush=True)
    require(gpu["Conv"] + gpu["FusedConv"] > 0, "Missing CUDA convolutions")
    require(gpu["TopK"] == (2 if "26" in path else 0), "TopK placement")
    require(
        not set(cpu).difference(
            {
                "Shape",
                "Gather",
                "Unsqueeze",
                "Concat",
                "Slice",
                "Cast",
                "Squeeze",
                "Add",
                "Sub",
                "Mul",
                "Div",
                "Equal",
                "Where",
                "Reshape",
                "Range",
                "ConstantOfShape",
                "Expand",
                "Size",
                "Split",
                "Mod",
            }
        ),
        cpu,
    )
    return dict(cuda=gpu, cpu=cpu)


def open_pair(image, texts):
    nets = {}
    for tag in TAGS:
        net = Runtime(tag + ".onnx", image, provider_options={"use_tf32": "0"})
        opts = net.session.get_provider_options()["CUDAExecutionProvider"]
        require(
            opts["use_tf32"] == "0" and opts["cudnn_conv_algo_search"] == "HEURISTIC",
            opts,
        )
        require(net.has_text and net.ranked == (tag == "yoloe26"), tag)
        net.bind(texts[tag])
        nets[tag] = net
    return nets


def verify_bound(tag, raw, rows, workspace_rows=None):
    if tag == "yoloe26":
        ranks = np.flatnonzero(raw[0, :, 4] >= np.float32(0.15))
        xmin, ymin, xmax, ymax, score, label = raw[0, ranks].T
        expected = np.column_stack(
            (
                ranks,
                label,
                score,
                (xmin + xmax) / 2,
                (ymin + ymax) / 2,
                xmax - xmin,
                ymax - ymin,
            )
        ).astype(np.float32)
    else:
        direct = replay(*winners(raw[0], 80))
        np.testing.assert_array_equal(direct, workspace_rows)
        expected = nms(direct)
    np.testing.assert_array_equal(expected, rows)


def bound_checks(folder, items, nets, workspace, records):
    from backends import upload

    hashes = {
        (row["tag"], row["image"]): row["output"]
        for row in records
        if row["case"] == "all"
    }
    checks = []
    for item in items:
        guard()
        host = load_image(item)
        for tag, net in nets.items():
            upload(net.image, host)
            rows = net.final(workspace)
            raw = net.output.numpy()
            direct = None if net.ranked else workspace.select(net.output, 80).copy()
            try:
                verify_bound(tag, raw, rows, direct)
                require(
                    hashed(raw) == hashes[tag, item["id"]], "Bound vs unbound output"
                )
            except (ValueError, AssertionError):
                np.savez(folder / "binding-failure.npz", image=host, raw=raw, rows=rows)
                raise
            checks.append(
                dict(
                    tag=tag,
                    image=item["id"],
                    output=hashed(raw),
                    final=hashed(rows),
                    count=len(rows),
                    candidates=len(rows) if net.ranked else len(direct),
                    raw_bytes=raw.nbytes,
                    host_bytes=rows.nbytes,
                )
            )
    require(len(checks) == len(hashes) == 128, "Binding coverage")
    write_json(folder / "binding.json", checks)


def collect(folder, items, nets, workspace):
    from backends import upload

    quality = folder / "quality"
    quality.mkdir()
    expected = {}
    for index, item in enumerate(items):
        guard()
        host = load_image(item)
        payload = {}
        for tag, net in nets.items():
            try:
                upload(net.image, host)
                rows = net.final(workspace)
                payload[tag] = rows
                raw = net.output.numpy()
                if net.ranked:
                    payload["ranked"] = raw
                    verify_bound(tag, raw, rows)
                else:
                    require(raw.shape == (1, 84, 33600), "Dense shape")
                    verify_bound(tag, raw, rows, workspace.select(net.output, 80))
                    payload["dense"], payload["labels"] = winners(raw[0], 80)
                expected[tag, item["id"]] = hashed(rows)
            except Exception:
                np.savez(folder / "failure.npz", image=item["id"], tag=tag, **payload)
                np.save(folder / "raw.npy", net.output.numpy())
                raise
        np.savez(quality / f"{item['id']}.npz", **payload)
        if index % 100 == 0:
            print("quality", index + 1, flush=True)
    require(len(expected) == 10000, "Quality coverage")
    calls = 0
    with (folder / "timing.jsonl").open("x") as log:
        for repeat, block, tag in schedule():
            guard()
            net = nets[tag]
            group = items[40 * block : 40 * (block + 1)]
            images = [load_image(item) for item in group]
            for slot in range(-3, 40):
                index = slot if slot >= 0 else slot + 3
                number = group[index]["id"]
                rows = None
                try:
                    upload(net.image, images[index])
                    start = perf_counter_ns()
                    rows = net.final(workspace)
                    elapsed = perf_counter_ns() - start
                    require(hashed(rows) == expected[tag, number], "Timed output drift")
                except Exception:
                    np.savez(
                        folder / "failure.npz",
                        image=number,
                        tag=tag,
                        call=calls,
                        rows=[] if rows is None else rows,
                    )
                    np.save(folder / "raw.npy", net.output.numpy())
                    raise
                log.write(
                    json.dumps(
                        dict(
                            round=repeat,
                            block=block,
                            tag=tag,
                            slot=slot,
                            image=number,
                            ns=elapsed,
                            host_bytes=rows.nbytes,
                            candidates=len(rows)
                            if net.ranked
                            else workspace.selected_count,
                        )
                    )
                    + "\n"
                )
                calls += 1
            log.flush()
    guard()
    require(calls == 21500, "Timing coverage")
    write_json(
        folder / "complete.json",
        dict(
            calls=calls,
            timing=digest(log.name),
            quality={path.name: digest(path) for path in quality.glob("*.npz")},
        ),
    )


def run(folder):
    import torch
    from compare import gpu

    guard()
    identity = device()
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    items = manifest["images"]
    require(
        len(items) == 5000
        and digest("instances_val2017.json") == manifest["annotations"],
        "Inputs",
    )
    folder.mkdir()
    pilot = folder / "pilot"
    pilot.mkdir()
    torch.set_num_threads(4)
    texts = {tag: np.load(tag + "-80.npy") for tag in TAGS}
    host = load_image(items[0])
    profiles = {
        path: placement(
            path + ".onnx", dict(images=host, text=texts[path.split("-")[0]])
        )
        for path in (*TAGS, "yoloe26-probe")
    }
    write_json(folder / "placement.json", profiles)
    records = []
    with torch.inference_mode():
        for tag in reversed(TAGS):
            records.extend(check(tag, items[:64], True, pilot))
    failures = verify_records(records, items[:64])
    write_json(
        folder / "parity.json",
        dict(device=identity, failures=failures, calls=len(records)),
    )
    nets = open_pair(gpu(host), texts)
    with Filter(80) as workspace:
        bound_checks(folder, items[:64], nets, workspace, records)
        guard()
        require(not failures, f"D64 rejected: {failures}")
        require(device() == identity, "Device changed")
        subprocess.run(["sha256sum", "-c", "--quiet", "freeze.sha256"], check=True)
        collect(folder, items, nets, workspace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run(parser.parse_args().run)
