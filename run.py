"""Reproducible, restartable COCO experiments. Each step runs in its own process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
NATIVE = MODEL / "native"
sys.path.insert(0, str(MODEL))
from vocabulary import K, IDS, LABELS

CACHE = ROOT / ".work"
TAG = str(K) if IDS == tuple(range(K)) else "-".join(map(str, IDS))
OUT = CACHE / TAG
WEIGHT = "yolov8s-worldv2.pt"
ASSETS = {
    WEIGHT: (
        "v8.3.0",
        "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
    ),
    "coco128.zip": (
        "v0.0.0",
        "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e",
    ),
}
os.environ.update(
    PYTHONPATH=os.pathsep.join([str(MODEL), str(NATIVE), os.getenv("PYTHONPATH", "")]),
    YOLO_OFFLINE="true",
    MPLBACKEND="Agg",
    OPENBLAS_NUM_THREADS="1",
)
sys.path.insert(0, str(NATIVE))


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch():
    for name, (version, sha) in ASSETS.items():
        p = CACHE / name
        if p.exists() and digest(p) == sha:
            continue
        tmp = p.with_suffix(".part")
        url = (
            f"https://github.com/ultralytics/assets/releases/download/{version}/{name}"
        )
        sp.run(["curl", "-fsSL", "--retry", "4", "-o", tmp, url], check=True)
        if digest(tmp) != sha:
            raise ValueError(f"Checksum mismatch: {name}")
        tmp.replace(p)
    with zipfile.ZipFile(CACHE / "coco128.zip") as z:
        for item in z.namelist():
            if not item.endswith((".jpg", ".txt")) or "/train2017/" not in item:
                continue
            dest = (
                Path("images" if item.endswith(".jpg") else "labels") / Path(item).name
            )
            dest.parent.mkdir(exist_ok=True)
            data = z.read(item)
            if not dest.exists() or dest.read_bytes() != data:
                dest.write_bytes(data)
    if len(list(Path("images").glob("*.jpg"))) != 128:
        raise ValueError("Unexpected image count")
    gt = [p.with_suffix(".txt").name for p in Path("images").glob("*.jpg")]
    labels = [Path("labels") / name for name in gt if (Path("labels") / name).exists()]
    cats = [
        int(line.split()[0])
        for p in labels
        for line in p.read_text().splitlines()
        if line.strip() and int(line.split()[0]) in IDS
    ]
    info = dict(
        ids=IDS,
        labels=LABELS,
        labeled=len(labels),
        represented=len(set(cats)),
        boxes=len(cats),
    )
    Path("dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"{K} prompts, {len(labels)} labeled images, {len(set(cats))} represented, {len(cats)} boxes"
    )


def call(*args, csv=None):
    print("+", *args, flush=True)
    if csv:
        tmp = Path(csv + ".tmp")
        with tmp.open("w") as f:
            sp.run(args, stdout=f, check=True)
        tmp.replace(csv)
    else:
        sp.run(args, check=True)


def py(script, *args, **kw):
    call(sys.executable, NATIVE / script, *args, **kw)


def stage(name, outputs, fn):
    stamp = Path(name + ".json")
    if not force and stamp.exists():
        record = json.loads(stamp.read_text())
        if (
            record["key"] == key
            and set(record["files"]) == set(outputs)
            and all(
                Path(p).is_file() and digest(Path(p)) == sha
                for p, sha in record["files"].items()
            )
        ):
            print("cache hit", name, flush=True)
            return
    print("building", name, flush=True)
    stamp.unlink(missing_ok=True)
    fn()
    meta = dict(key=key, files={p: digest(Path(p)) for p in outputs})
    stamp.write_text(json.dumps(meta, indent=2) + "\n")


def compile_cuda(n):
    call(
        "nvcc",
        "-O3",
        "-std=c++17",
        "-arch=sm_" + arch,
        "-Xcompiler=-fPIC,-march=native",
        f"-DACTIVE_CLASSES={n}",
        "--shared",
        NATIVE / "filter.cu",
        "-o",
        f"filter-{n}.so",
    )


def build_trt():
    trt = Path(os.getenv("TRT_ROOT", "/usr"))
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    call(
        "g++",
        "-std=c++17",
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{cuda}/include",
        f"-I{trt}/include",
        NATIVE / "trt.cpp",
        f"-L{trt}/lib",
        f"-L{cuda}/lib64",
        "-lnvinfer",
        "-lnvinfer_plugin",
        "-lnvonnxparser",
        "-lcudart",
        "-o",
        "libbackend.so",
    )
    py("build.py")


def main():
    global force, key, arch
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices="doctor fetch export compile demo verify batch-check build benchmark evaluate pipeline study report regression reproduce rows open-demo open-freeze open-check open-bench open-ort open-deploy open-profiles open-rebuilds open-sensitivity open-pair open-padding open-padding-precision open-batch open-eval".split(),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument(
        "--backend",
        default=os.getenv("BACKEND", "ort32"),
        choices=["ort32", "ort16", "trt16"],
    )
    parser.add_argument("--model", choices=["world", "yoloe"], default="world")
    parser.add_argument(
        "--words",
        action="append",
        help="comma-separated phrases, repeat to switch sets",
    )
    parser.add_argument(
        "--pad",
        choices=["zero", "repeat"],
        help="open-demo only, fill to 80 input rows",
    )
    args = parser.parse_args()
    a = args.action
    force = args.force
    if a.startswith("open-") and IDS != tuple(range(80)):
        parser.error("Use --words with the open workflow, not PROMPTS")
    if a in ("rows", "study") and IDS != tuple(range(80)):
        parser.error("Use PROMPTS=80 for the fixed-vocabulary study")
    if a == "regression" and IDS != tuple(range(72)):
        parser.error("Use PROMPTS=72 for regression")
    inputs = [p.resolve() for p in args.images or []]
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)
    if a == "fetch":
        return fetch()
    gpu = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if len(gpu.splitlines()) != 1:
        raise ValueError("Expose exactly one GPU to the process")
    arch = gpu.split(",")[1].strip().replace(".", "")
    if a == "batch-check":
        compile_cuda(K)
        return py("batch_check.py")
    import onnxruntime as ort
    import numpy as np
    import torch
    import ultralytics
    import onnx
    import matplotlib
    from pycocotools import cocoeval

    device = ort.OrtValue.ortvalue_from_numpy(np.ones(1, np.float32), "cuda", 0)
    if device.device_name().lower() != "cuda":
        raise RuntimeError("CUDA required")
    versions = [
        gpu,
        torch.__version__,
        ort.__version__,
        ultralytics.__version__,
        onnx.__version__,
        np.__version__,
        sp.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
        os.getenv("TENSORRT_VERSION", ""),
        os.getenv("CUDNN_VERSION", ""),
        os.getenv("CUDA_VERSION", ""),
    ]
    print(versions[:-1], flush=True)
    if a == "doctor":
        for tool in ["curl", "g++", "nvcc"]:
            if not shutil.which(tool):
                raise RuntimeError(tool)
        return
    fetch()
    code = sorted(
        [
            *MODEL.glob("*.py"),
            *NATIVE.glob("*.py"),
            *NATIVE.glob("*.cu"),
            NATIVE / "trt.cpp",
            ROOT / "run.py",
        ]
    )
    key = hashlib.sha256(
        repr([versions, IDS, ASSETS, [digest(p) for p in code]]).encode()
    ).hexdigest()
    if a.startswith("open-"):
        from open_workflow import open_workflow

        return open_workflow(args, inputs, CACHE, NATIVE, call, py, stage, compile_cuda)
    if a == "report":
        return py("render.py", "report")
    if a == "evaluate":
        return py("quality.py", csv="quality.csv")
    if a != "compile":
        stage(
            "export",
            [
                "raw.onnx",
                "orig.onnx",
                "v1.onnx",
                "squeeze.onnx",
                "v11.onnx",
                "full-orig.onnx",
                "full-v1.onnx",
                "full-v11.onnx",
            ],
            lambda: py("export_variants.py", CACHE / WEIGHT),
        )
    if a == "export":
        return
    stage("compile", [f"filter-{K}.so"], lambda: compile_cuda(K))
    if a == "compile":
        return
    if a == "demo" and args.backend == "ort32":
        return py("render.py", "demo", args.backend, *inputs)
    if a == "rows":
        for n in (1, 5, 20, 40):
            stage(f"compile-{n}", [f"filter-{n}.so"], lambda: compile_cuda(n))
        for prefix, options in [("density", ["--synthetic"]), ("real", [])]:
            name = prefix + ".csv"
            py("rows.py", *options, "--out", name + ".tmp")
            py("rows_summary.py", name + ".tmp", *options, csv=prefix + "-summary.csv")
            Path(name + ".tmp").replace(name)
        call(sys.executable, ROOT / "tools" / "plot_rows.py", ".")
        return
    if a not in ("verify", "study"):
        stage("fp16", ["half.onnx"], lambda: py("fp16.py"))
        if a != "demo" or args.backend == "trt16":
            stage("engine", ["detector.plan", "libbackend.so"], build_trt)
        if a == "build":
            return
        if a == "demo":
            return py("render.py", "demo", args.backend, *inputs)
    if a in ("reproduce", "verify", "study"):
        stage(
            "tensors",
            ["raw/" + p.stem + ".bin" for p in sorted(Path("images").glob("*.jpg"))],
            lambda: py("tensors.py"),
        )
    if a in ("verify", "reproduce"):
        py("check.py")
        py("batch_check.py", "--raw", "raw")
        py(
            "compare.py",
            "--modes",
            "contiguous,allocate,reuse,mapped,orig,v1,v11",
            csv="stages.csv",
        )
        py(
            "compare.py",
            "--images",
            "images",
            "--modes",
            "contiguous,mapped,full-v11",
            csv="integrated.csv",
        )
    if a in ("benchmark", "reproduce", "regression"):
        py("precision.py", csv="latency.csv")
        py("quality.py", csv="quality.csv")
    if a == "regression":
        py("regression.py", arch)
    if a in ("pipeline", "reproduce"):
        py("pipeline.py", csv="throughput.csv")
    if a in ("study", "reproduce") and K == 80 and IDS == tuple(range(80)):
        for n in (1, 5, 20, 40, 72):
            stage(f"compile-{n}", [f"filter-{n}.so"], lambda: compile_cuda(n))
        py("study.py", csv="study.csv")
        call(sys.executable, ROOT / "tools/summarize.py", "study")
    if a == "reproduce":
        py("render.py", "report")


if __name__ == "__main__":
    main()
