"""Sample device and process memory around isolated single-size TRT workers."""

import argparse
import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from paired import MODELS, SIZES, require, table, write_json


class Process(ct.Structure):
    _fields_ = [
        ("pid", ct.c_uint),
        ("bytes", ct.c_ulonglong),
        ("gpu", ct.c_uint),
        ("instance", ct.c_uint),
    ]


class Memory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


def check(status):
    require(status == 0, f"NVML error {status}")


class Monitor:
    def __init__(self):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        check(self.lib.nvmlInit_v2())
        self.handle = ct.c_void_p()
        devices = ct.c_uint()
        check(self.lib.nvmlDeviceGetCount_v2(ct.byref(devices)))
        require(devices.value == 1, "Expose one device")
        check(self.lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)))

    def sample(self):
        memory = Memory()
        processes = (Process * 16)()
        count = ct.c_uint(16)
        check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(memory)))
        check(
            self.lib.nvmlDeviceGetComputeRunningProcesses_v3(
                self.handle, ct.byref(count), processes
            )
        )
        require(count.value <= 1, "Competing processes")
        return time.time_ns(), memory.used, processes[0].bytes, processes[0].pid


def sweep(run, python):
    monitor = Monitor()
    worker = Path(__file__).with_name("paired_collect.py")
    folder = run / "memory"
    folder.mkdir(exist_ok=True)
    for index in range(3):
        for model in MODELS:
            for batch in SIZES:
                name = f"{model}-{batch}-{index}"
                path = folder / (name + ".json")
                require(not path.exists(), name)
                samples = [monitor.sample()]
                require(not samples[0][-1], "Busy GPU")
                with (folder / (name + ".log")).open("x") as log:
                    child = subprocess.Popen(
                        [
                            python,
                            str(worker),
                            "memory",
                            str(run),
                            "--model",
                            model,
                            "--batch",
                            str(batch),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    try:
                        while child.poll() is None:
                            samples.append(monitor.sample())
                            time.sleep(0.01)
                    finally:
                        if child.poll() is None:
                            child.terminate()
                            child.wait()
                    require(child.returncode == 0, name)
                stamps = {
                    line.split()[0]: int(line.split()[1])
                    for line in (folder / (name + ".log")).read_text().splitlines()
                    if line.startswith(("bind ", "warm ", "end "))
                }
                require(stamps["bind"] < stamps["warm"] < stamps["end"], name)
                write_json(path, dict(stamps=stamps, samples=samples))
                array = np.array(samples, dtype=np.int64)
                require(len(set(array[:, 3]) - {0}) == 1, name)
                spacing = np.diff(array[:, 0]) / 1e6
                active = array[:, 0] <= stamps["end"]
                peak = array[active, 1].max()
                checkpoints = {
                    key: array[np.searchsorted(array[:, 0], stamps[key]), 2] / 2**20
                    for key in ("bind", "warm")
                }
                yield dict(
                    model=model,
                    batch=batch,
                    repeat=index,
                    idle=samples[0][1] / 2**20,
                    peak=peak / 2**20,
                    adjusted=(peak - samples[0][1]) / 2**20,
                    process_peak=array[active, 2].max() / 2**20,
                    median_ms=np.median(spacing),
                    max_ms=spacing.max(),
                    **checkpoints,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    table(args.run / "memory.csv", sweep(args.run, args.python))
