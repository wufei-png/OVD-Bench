"""Rebuild v1.4.0 at 72 prompts. Compare under the same engine plans."""

import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import onnx
from vocabulary import IDS

REV = "b5178b591812ed684d90517dd6e91827f68abdac"
SHA = "9057377fa7960132c2248ee4564f22e8cbb70e5df1dc702b724f9225d343e6f5"


def old_code():
    archive = Path("legacy.tar.gz")
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "-o",
                archive,
                f"https://codeload.github.com/wufei-png/yolo-world-candidate-filter/tar.gz/{REV}",
            ],
            check=True,
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Legacy source hash mismatch")
    root = Path("legacy").resolve()
    with tarfile.open(archive) as tar:
        for entry in tar:
            parts = Path(entry.name).parts
            if (
                entry.isfile()
                and parts[1] == "model"
                and entry.name.endswith((".py", ".cu", ".cpp"))
            ):
                dest = root.joinpath(*parts[2:])
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(tar.extractfile(entry).read())
    return root


if __name__ == "__main__":
    if IDS != tuple(range(72)):
        sys.exit("Use PROMPTS=72")
    root = old_code()
    env = dict(
        os.environ,
        PYTHONPATH=str(root)
        + ":"
        + str(root / "native")
        + ":"
        + os.getenv("PYTHONPATH", ""),
    )
    subprocess.run(
        [
            sys.executable,
            root / "export.py",
            Path("../yolov8s-worldv2.pt").resolve(),
            "--raw",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    if onnx.load(next(root.glob("*-raw.onnx"))).graph != onnx.load("raw.onnx").graph:
        raise RuntimeError("The 72-class raw graphs differ")
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=sm_" + sys.argv[1],
            "-Xcompiler=-fPIC,-march=native",
            "--shared",
            "filter.cu",
            "-o",
            "libfilter.so",
        ],
        cwd=root / "native",
        check=True,
    )
    with open("legacy.csv", "w") as out:
        subprocess.run(
            [sys.executable, root / "native/precision.py", "--save", "legacy.npz"],
            env=env,
            stdout=out,
            check=True,
        )
    with np.load("legacy.npz") as old, np.load("candidates.npz") as new:
        if set(old.files) != set(new.files) or len(old.files) != 384:
            raise RuntimeError("Incomplete prediction sets")
        for name in old.files:
            np.testing.assert_array_equal(old[name], new[name], err_msg=name)
    print("Identical raw graphs and 384 matching pre-NMS arrays")
