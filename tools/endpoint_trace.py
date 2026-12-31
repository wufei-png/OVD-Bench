"""Check host / CUPTI alignment and the device evidence for the pilot."""

import ctypes
import json
import os
import threading
from collections import namedtuple
from pathlib import Path
from time import perf_counter_ns

import numpy as np

Activity = namedtuple("Activity", "kind start end correlation owner lane value name")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def marker():
    cuda = ctypes.CDLL("libcudart.so.12")
    sync = cuda.cudaDeviceSynchronize
    start = perf_counter_ns()
    status = sync()
    end = perf_counter_ns()
    require(status == 0, "Alignment fence")
    return [start, end]


def start_trace(folder):
    lib = ctypes.CDLL("./activity.so")
    lib.start_trace(os.fsencode(folder / "events.tsv"))
    return lib, marker()


def finish_trace(folder, tracer):
    lib, first = tracer
    last = marker()
    lib.finish_trace()
    info = dict(pid=os.getpid(), tid=threading.get_native_id(), markers=[first, last])
    (folder / "markers.json").write_text(json.dumps(info))


def read_trace(folder):
    info = json.loads((folder / "markers.json").read_text())
    events = []
    with (folder / "events.tsv").open() as stream:
        for line in stream:
            kind, *fields, name = line.rstrip("\n").split("\t")
            events.append(Activity(kind, *map(int, fields), name))
    events.sort(key=lambda a: a.start)
    fences = [a for a in events if a.name.startswith("cudaDeviceSynchronize")
              and a.owner == info["pid"] and a.lane == info["tid"]]
    for start, end in info["markers"]:
        matches = [a for a in fences if start <= a.start <= a.end <= end]
        require(len(matches) == 1, "Unaligned CPU/CUPTI timestamps")
    return events


def smoke():
    from compare import gpu
    from path_b import Filter

    folder = Path("smoke")
    folder.mkdir()
    raw = np.zeros((1, 84, 33600), np.float32)
    raw[0, 4, 7] = .15
    value = gpu(raw)
    with Filter(80) as workspace:
        workspace.select(value, 80)
        tracer = start_trace(folder)
        start = perf_counter_ns()
        rows = workspace.select(value, 80)
        end = perf_counter_ns()
        finish_trace(folder, tracer)
        require(rows.shape == (1, 7) and rows[0, 0] == 7, "Synthetic scan")
    events = read_trace(folder)
    ops = [a for a in events if a.kind in ("kernel", "copy")]
    require(len(ops) == 2 and ops[0].kind == "kernel" and ops[1].name == "D2H"
            and ops[1].value == 4 and ops[0].lane == ops[1].lane
            and start <= ops[0].start < ops[0].end <= ops[1].start < ops[1].end <= end,
            ("Missing or misaligned device work", ops, start, end))
    for op in ops:
        require(any(a.correlation == op.correlation and a.kind in ("runtime", "driver")
                    and a.lane == threading.get_native_id() and start <= a.start <= op.start
                    for a in events), "Missing API correlation")
    print("CUPTI smoke passed", len(events), "activities", flush=True)


if __name__ == "__main__":
    smoke()


def overlapping(activities, begin, end):
    """Union of activity time within the host window, in ns."""
    elapsed = 0
    cursor = begin
    for event in activities:
        left = max(cursor, event.start)
        right = min(end, event.end)
        if right > left:
            elapsed += right - left
            cursor = right
    return elapsed


def timelines(folder):
    """Join by correlation ID and report occupancy, never credit a wait as savings."""
    events = read_trace(folder)
    api = {a.correlation: a for a in events if a.kind in ("driver", "runtime")}
    device = [a for a in events if a.kind in ("kernel", "copy", "set")]
    index = 0
    for line in (folder / "calls.jsonl").read_text().splitlines():
        row = json.loads(line)
        start = row["start_ns"]
        end = start + row["ns"]
        while index < len(device) and device[index].end <= start:
            index += 1
        ops = []
        while index < len(device) and device[index].start < end:
            op = device[index]
            require(start <= op.start < op.end <= end, "Device boundary")
            require(op.correlation in api and start <= api[op.correlation].start <= op.start,
                    "Device correlation")
            ops.append(op)
            index += 1
        kernels = [op for op in ops if op.kind == "kernel"]
        copies = [op for op in ops if op.kind == "copy" and op.name == "D2H"]
        expected = 4 if row["tag"] == "yoloe" else 7200
        require(kernels and any(op.value == expected for op in copies), "Return coverage")
        if row["slot"] < 0:
            continue
        values = dict(endpoint=row["ns"], device=overlapping(ops, start, end),
                      kernel=overlapping(kernels, start, end),
                      d2h=overlapping(copies, start, end))
        for left, right, name in row["spans"]:
            values[name] = right - left
            values[name + "_busy"] = overlapping(ops, start + left, start + right)
        yield row, values
