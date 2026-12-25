"""Collect sealed quality shards, repeat controls and batch timing on one GPU."""

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np

from backends import upload
from compare import gpu
from open_runtime import Runtime
from paired import (
    MODELS,
    SETTINGS,
    SIZES,
    Setting,
    assignment,
    checked,
    digest,
    groups,
    hashed,
    load_image,
    replay,
    require,
    save_shard,
    shards,
    table,
    verify_shard,
    winners,
    write_json,
)
from path_b import Filter
from postprocess import nms


@contextmanager
def measured(costs, stage):
    start = perf_counter()
    yield
    costs[stage] += perf_counter() - start


def bind(net, setting, text, image):
    net.bind(
        text[:, : setting.active],
        setting.width,
        setting.case.startswith("repeat"),
        mask=setting.case == "mask",
        image=image,
    )


def open_net(setting, image, profile=None):
    net = Runtime(
        setting.artifact, image, provider_options={"use_tf32": "0"}, profile=profile
    )
    if net.trt:
        require(net.engine.num_optimization_profiles == 1, "Profile count")
        name = "images" if setting.family == "B" else "text"
        axis = 0 if name == "images" else 1
        sizes = tuple(
            shape[axis] for shape in net.engine.get_tensor_profile_shape(name, 0)
        )
        require(sizes == ((1, 4, 8) if axis == 0 else (1, 5, 80)), sizes)
    else:
        options = net.session.get_provider_options()["CUDAExecutionProvider"]
        require(
            options.get("use_tf32") == "0"
            and options["cudnn_conv_algo_search"] == "HEURISTIC",
            options,
        )
    return net


def output(net, workspace, setting):
    result = net.run(workspace, batched=setting.family == "B")
    return result if setting.family == "B" else [result]


def capture(net, workspace, setting, records, folder, offset, costs, repeat, pool):
    with measured(costs, "direct"):
        direct = [array.copy() for array in output(net, workspace, setting)]
        kept = [nms(array) for array in direct]
    with measured(costs, "readback"):
        raw = net.output.numpy()
    require(raw.shape == (setting.batch, 4 + setting.width, 33600), raw.shape)
    for slot, values in enumerate(raw):
        index = offset + slot
        task = pool.submit(
            validate, values, direct[slot], kept[slot], setting, folder, index, repeat
        )
        if repeat:
            require(
                records[index].result()[-1] == task.result()[-1],
                f"Repeat drift {setting.name} {index}",
            )
        else:
            records.append(task)
            if len(records) > 12:
                records[-13].result()


def validate(values, direct, kept, setting, folder, index, repeat):
    dense, labels = winners(values, setting.active)
    rows = replay(dense, labels)
    require(
        np.array_equal(direct, rows) and np.array_equal(kept, nms(rows)),
        setting.name,
    )
    raw_hash = hashed(values)
    if index < 64 and not repeat:
        np.save(folder / f"{setting.case}-{index}.npy", values[: 4 + setting.active])
    return dense, labels, direct, kept, raw_hash


def collect_group(run, group, images, pilot, workspace, pool):
    base = group[0]
    folder = run / base.group
    folder.mkdir(exist_ok=True)
    text = np.load(base.model + ".npy")
    buffers = {
        setting.batch: gpu(np.zeros((setting.batch, 3, 1280, 1280), np.float32))
        for setting in group
    }
    net = open_net(base, buffers[1])
    names = [setting.case + ".npz" for setting in group]
    try:
        for start, items in shards(images):
            dest = folder / str(start)
            if dest.exists():
                verify_shard(dest, run, items, names)
                continue
            tmp = folder / f"{start}.partial-{time.time_ns()}"
            tmp.mkdir()
            costs = Counter()
            records = {setting: [] for setting in group}
            begin = perf_counter()
            for attempt in range(2 if pilot else 1):
                for block in range(0, len(items), 8):
                    with measured(costs, "prepare"):
                        samples = np.concatenate(
                            list(pool.map(load_image, items[block : block + 8]))
                        )
                    if base.family == "B":
                        for setting in group:
                            batch = setting.batch
                            buffer = buffers[batch]
                            with measured(costs, "bind"):
                                bind(net, setting, text, buffer)
                            for pos in range(0, len(samples), batch):
                                with measured(costs, "upload"):
                                    upload(buffer, samples[pos : pos + batch])
                                capture(
                                    net,
                                    workspace,
                                    setting,
                                    records[setting],
                                    tmp,
                                    start + block + pos,
                                    costs,
                                    attempt,
                                    pool,
                                )
                    else:
                        for pos in range(len(samples)):
                            with measured(costs, "upload"):
                                upload(buffers[1], samples[pos : pos + 1])
                            shift = (start + block + pos) % 3
                            for setting in group[shift:] + group[:shift]:
                                with measured(costs, "bind"):
                                    bind(net, setting, text, buffers[1])
                                capture(
                                    net,
                                    workspace,
                                    setting,
                                    records[setting],
                                    tmp,
                                    start + block + pos,
                                    costs,
                                    attempt,
                                    pool,
                                )
                with measured(costs, "drain"):
                    for tasks in records.values():
                        for task in tasks:
                            task.result()
                costs[f"pass{attempt}"] = perf_counter() - begin
            ids = [item["id"] for item in items]
            with measured(costs, "seal"):
                for setting in group:
                    path = tmp / (setting.case + ".npz")
                    save_shard(path, ids, [task.result() for task in records[setting]])
                    for _ in checked(path, items):
                        pass
                hashes = {name: digest(tmp / name) for name in names}
                diagnostics = {path.name: digest(path) for path in tmp.glob("*.npy")}
            costs["elapsed"] = perf_counter() - begin
            write_json(
                tmp / "seal.json",
                dict(
                    identity=digest(run / "identity.json"),
                    ids=ids,
                    hashes=hashes,
                    diagnostics=diagnostics,
                    costs=costs,
                    attempts=1 + int(pilot),
                    start=start,
                ),
            )
            tmp.rename(dest)
            print(base.group, start, len(ids), dict(costs), flush=True)
    finally:
        net.close()


def controls(run, images, workspace):
    samples = [load_image(item) for item in images[:64]]
    results = []
    for group in groups():
        base = group[0]
        if base.active == 5 or (base.family == "B" and base.backend != "trt16"):
            continue
        text = np.load(base.model + ".npy")
        for batch in (2, 4) if base.family == "B" else (1,):
            image = gpu(np.concatenate(samples[:batch]))
            profiling = not base.backend.startswith("trt")
            net = open_net(base, image, run / base.group if profiling else None)
            for index, sample in enumerate(samples):
                if batch == 1:
                    upload(image, sample)
                    signatures = []
                    for setting in group:
                        bind(
                            net,
                            Setting(
                                base.family, base.model, base.backend, 80, setting.case
                            ),
                            text,
                            image,
                        )
                        signatures.append(
                            (hashed(net.run(workspace)), hashed(net.output.numpy()))
                        )
                    require(len(set(signatures)) == 1, f"no-op {base.group} {index}")
                    results.append(
                        dict(
                            group=base.group,
                            index=index,
                            batch=1,
                            control="no-op",
                            raw_changed=0,
                            candidates_changed=0,
                        )
                    )
                else:
                    setting = group[SIZES.index(batch)]
                    bind(net, setting, text, image)
                    slot = index % batch
                    next_start = (index - slot + batch) % 64
                    adjacent = samples[next_start : next_start + batch]
                    adjacent[slot] = sample
                    expected = np.load(run / base.group / "0" / f"{batch}-{index}.npy")
                    for case, inputs in (
                        ("slot", [sample] * batch),
                        ("neighbors", adjacent),
                    ):
                        upload(image, np.concatenate(inputs))
                        rows = output(net, workspace, setting)
                        raw = net.output.numpy()
                        positions = range(batch) if case == "slot" else [slot]
                        ref = raw[slot] if case == "slot" else expected
                        baseline = replay(*winners(ref, 80))
                        results.append(
                            dict(
                                group=base.group,
                                index=index,
                                batch=batch,
                                control=case,
                                raw_changed=sum(
                                    not np.array_equal(raw[pos], ref)
                                    for pos in positions
                                ),
                                candidates_changed=sum(
                                    not np.array_equal(rows[pos], baseline)
                                    for pos in positions
                                ),
                            )
                        )
            if profiling:
                trace = Path(net.session.end_profiling())
                placement = {
                    entry["name"]: entry["args"]["provider"]
                    for entry in json.loads(trace.read_text())
                    if entry.get("args", {}).get("provider")
                }
                require("CUDAExecutionProvider" in placement.values(), base.group)
                write_json(run / (base.group + "-placement.json"), placement)
            net.close()
    table(run / "controls.csv", results)


def compare_batch(run, model, size, items):
    predictions = {}
    folder = run / f"B80-{model}-trt16"
    for start, block in shards(items):
        path = folder / str(start)
        verify_shard(path, run, block, [f"{batch}.npz" for batch in SIZES])
        with np.load(path / f"{size}.npz") as source:
            require(
                source["ids"].tolist() == [item["id"] for item in block],
                "Timing assignments",
            )
            rows, kept, offsets, ends = (
                source[key] for key in ("rows", "kept", "offsets", "ends")
            )
            for index, item in enumerate(block):
                predictions[item["id"]] = (
                    rows[offsets[index] : offsets[index + 1]],
                    kept[ends[index] : ends[index + 1]],
                )
    return predictions


def timing(run, model, images, workspace, pool):
    require(len(images) == 5000, "Full timing only")
    reference = {size: compare_batch(run, model, size, images) for size in SIZES}
    text = np.load(model + ".npy")
    buffers = {size: gpu(np.zeros((size, 3, 1280, 1280), np.float32)) for size in SIZES}
    net = open_net(SETTINGS[f"B80-{model}-trt16-1"], buffers[1])
    folder = run / f"time-{model}"
    folder.mkdir(exist_ok=True)
    for block in range(125):
        path = folder / f"{block}.json"
        if path.exists():
            continue
        items = images[block * 40 : block * 40 + 40]
        samples = np.concatenate(list(pool.map(load_image, items)))
        calls = []
        for round_id in range(3):
            shift = (block + round_id) % 3
            order = SIZES[::-1] if block % 2 else SIZES
            for position, size in enumerate(order[shift:] + order[:shift]):
                image = buffers[size]
                net.bind(text, image=image)
                upload(image, samples[:size])
                for _ in range(3):
                    net.run(workspace, batched=True)
                for pos in range(0, 40, size):
                    ids = [item["id"] for item in items[pos : pos + size]]
                    upload(image, samples[pos : pos + size])
                    stamp = time.time_ns()
                    begin = time.perf_counter_ns()
                    rows = net.run(workspace, batched=True)
                    ordered = time.perf_counter_ns()
                    boxes = [nms(array) for array in rows]
                    end = time.perf_counter_ns()
                    for number, direct, kept in zip(ids, rows, boxes, strict=True):
                        before, after = reference[size][number]
                        require(
                            np.array_equal(before, direct)
                            and np.array_equal(after, kept),
                            f"Timing drift {number}",
                        )
                    calls.append(
                        dict(
                            block=block,
                            round=round_id,
                            position=position,
                            batch=size,
                            ids=ids,
                            stamp=stamp,
                            ordered=ordered - begin,
                            nms_end=end - begin,
                            candidates=sum(map(len, rows)),
                            boxes=sum(map(len, boxes)),
                        )
                    )
        write_json(path, calls)
        print(model, block, len(calls), flush=True)
    net.close()


def memory(run, model, size, images, workspace):
    buffer = gpu(np.zeros((size, 3, 1280, 1280), np.float32))
    net = open_net(SETTINGS[f"B80-{model}-trt16-{size}"], buffer)
    net.bind(np.load(model + ".npy"), image=buffer)
    print("bind", time.time_ns(), flush=True)
    time.sleep(0.15)
    for index in range(0, 64, size):
        upload(
            buffer,
            np.concatenate([load_image(item) for item in images[index : index + size]]),
        )
        if not index:
            for _ in range(3):
                net.run(workspace, batched=True)
            print("warm", time.time_ns(), flush=True)
            time.sleep(0.15)
        for rows in net.run(workspace, batched=True):
            nms(rows)
    print("end", time.time_ns(), flush=True)
    net.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["pilot", "quality", "controls", "timing", "memory"]
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--batch", type=int, choices=SIZES)
    parser.add_argument("--group")
    args = parser.parse_args()
    run = args.run
    pilot = args.action in ("pilot", "controls")
    images = assignment(run, pilot)
    identity = json.loads((run / "identity.json").read_text())
    require(
        os.getenv("NVIDIA_TF32_OVERRIDE") == identity["tf32"]
        and identity["tf32"] in (None, "0"),
        "TF32",
    )
    require(digest("filter-80.so") == identity["binary"], "Filter drift")
    for name, sha in identity["artifacts"].items():
        require(digest(name) == sha, name)
    with Filter() as workspace, ThreadPoolExecutor(4) as pool:
        if args.action == "controls":
            controls(run, images, workspace)
        elif args.action == "timing":
            timing(run, args.model, images, workspace, pool)
        elif args.action == "memory":
            memory(run, args.model, args.batch, images, workspace)
        else:
            selected = [
                group for group in groups() if args.group in (None, group[0].group)
            ]
            require(selected, "Unknown group")
            for group in selected:
                collect_group(run, group, images, pilot, workspace, pool)


if __name__ == "__main__":
    main()
