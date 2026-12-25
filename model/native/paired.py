"""Frozen COCO assignment, run identity and lossless per-location records."""

import argparse
import csv
import hashlib
import json
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from postprocess import nms
from verify import preprocess
from vocabulary import COCO, K

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("world", "yoloe")
BACKENDS = ("ort32", "ort16", "trt16")
FILLS = ("exact", "zero", "repeat")
CONTROLS = ("mask", "zero_control", "repeat_control")
SCORES = (0.15, 0.16, 0.20, 0.25, 0.30)
SIZES = (1, 2, 4)
LOCATIONS = 33600


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as source:
        return (
            hashlib.file_digest(source, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else stream_hash(source)
        )


def stream_hash(source):
    state = hashlib.sha256()
    for chunk in iter(lambda: source.read(2**20), b""):
        state.update(chunk)
    return state.hexdigest()


def hashed(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".partial")
    tmp.write_text(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    tmp.replace(path)


def table(path, rows):
    rows = list(rows)
    require(rows, f"Empty table {path}")
    with Path(path).open("w") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass(frozen=True)
class Setting:
    family: str
    model: str
    backend: str
    active: int
    case: str

    @property
    def batch(self):
        return int(self.case) if self.family == "B" else 1

    @property
    def width(self):
        return self.active if self.case == "exact" else 80

    @property
    def group(self):
        return f"{self.family}{self.active}-{self.model}-{self.backend}"

    @property
    def name(self):
        return f"{self.group}-{self.case}"

    @property
    def artifact(self):
        stem = self.model + {"A": "-mask", "B": "-batch", "V": ""}[self.family]
        suffix = {
            "ort32": ".onnx",
            "ort16": "-half.onnx",
            "trt16": ".opt4.plan" if self.family == "B" else ".opt5.plan",
        }
        return stem + suffix[self.backend]


def groups():
    for active in (1, 5):
        yield [Setting("A", "world", "ort32", active, case) for case in CONTROLS]
        for model in MODELS:
            for backend in BACKENDS if active == 1 else BACKENDS[:2]:
                yield [Setting("V", model, backend, active, case) for case in FILLS]
    for model in MODELS:
        for backend in BACKENDS:
            sizes = SIZES if backend == "trt16" else (1, 4)
            yield [Setting("B", model, backend, 80, str(size)) for size in sizes]


SETTINGS = {setting.name: setting for group in groups() for setting in group}


def contrasts():
    for group in groups():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                yield left, right
    for model in MODELS:
        for size in ("1", "4"):
            for backend in BACKENDS[1:]:
                yield (
                    Setting("B", model, "ort32", 80, size),
                    Setting("B", model, backend, 80, size),
                )
    for active in (1, 5):
        for fill in FILLS[1:]:
            yield (
                Setting("V", "world", "ort32", active, fill),
                Setting("A", "world", "ort32", active, fill + "_control"),
            )


def load_image(item):
    tensor = np.ascontiguousarray(preprocess(Path("val2017") / item["file_name"]))
    require(hashed(tensor) == item["tensor"], f"Tensor mismatch {item['id']}")
    return tensor


def describe(item):
    path = Path("val2017") / item["file_name"]
    with Image.open(path) as image:
        require(image.size == (item["width"], item["height"]), path)
        scale = max(image.size)
        dims = [round(1280 * dim / scale) for dim in image.size]
    return dict(
        id=item["id"],
        file_name=path.name,
        width=item["width"],
        height=item["height"],
        resize=dims,
        pad=[(1280 - dim) // 2 for dim in dims],
        jpeg=digest(path),
        tensor=hashed(preprocess(path)),
    )


def inputs():
    truth = json.loads(Path("instances_val2017.json").read_text())
    categories = {
        item["id"]: item["name"]
        for item in sorted(truth["categories"], key=lambda item: item["id"])
    }
    require(
        K == 80
        and tuple(categories.values()) == COCO
        and len(truth["categories"]) == 80,
        "Category order",
    )
    images = truth["images"]
    ids = {item["id"] for item in images}
    require(
        len(ids) == len(images) == 5000
        and {path.name for path in Path("val2017").glob("*.jpg")}
        == {f"{number:012d}.jpg" for number in ids},
        "JPEG coverage",
    )
    require(
        all(item["file_name"] == f"{item['id']:012d}.jpg" for item in images),
        "JPEG IDs",
    )
    annotations = truth["annotations"]
    require(
        len({ann["id"] for ann in annotations}) == len(annotations)
        and all(
            ann["id"] > 0
            and ann["image_id"] in ids
            and ann["category_id"] in categories
            for ann in annotations
        ),
        "GT keys",
    )
    for active in (1, 5, 80):
        selected = [
            ann
            for ann in annotations
            if ann["category_id"] in list(categories)[:active]
        ]
        valid = [ann for ann in selected if not ann["iscrowd"]]
        print(
            active,
            "GT, crowd, positive images",
            len(valid),
            len(selected) - len(valid),
            len({ann["image_id"] for ann in valid}),
        )
    images.sort(
        key=lambda item: (
            hashlib.sha256(f"ovd-v1.16|{item['id']:012d}".encode()).digest(),
            item["id"],
        )
    )
    with ThreadPoolExecutor(4) as pool:
        manifest = list(pool.map(describe, images))
    write_json(
        "manifest.json",
        dict(
            images=manifest,
            categories=categories,
            annotations=digest("instances_val2017.json"),
        ),
    )


def source_files():
    paths = [
        ROOT / "V1_16_PROTOCOL.md",
        ROOT / "results/study.sha256",
        ROOT / "model/verify.py",
        ROOT / "model/vocabulary.py",
    ]
    native = ROOT / "model/native"
    paths += list(native.glob("paired*.py"))
    paths += list(native.glob("val_*.py"))
    paths += [native / "val_nms.cpp", native / "attention.py"]
    paths += [
        native / name
        for name in (
            "open_runtime.py",
            "backends.py",
            "compare.py",
            "filter.cu",
            "path_b.py",
            "quality.py",
            "postprocess.py",
            "engine.py",
        )
    ]
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def initialize(run, revision):
    require(not run.exists(), "Choose a fresh run ID")
    sources = source_files()
    known = {
        name: sha
        for sha, name in (
            line.split()
            for line in (ROOT / "results/study.sha256").read_text().splitlines()
        )
    }
    files = {setting.artifact for setting in SETTINGS.values()} | {
        model + ".npy" for model in MODELS
    }
    for name in sorted(files):
        require(digest(name) == known[name], name)
    for model in MODELS:
        text = np.load(model + ".npy")
        require(
            text.shape == (1, 80, 512)
            and text.dtype == np.float32
            and np.max(abs(np.linalg.norm(text, axis=2) - 1)) < 1e-5,
            "Text",
        )
    info = json.loads(Path("manifest.json").read_text())
    require(digest("instances_val2017.json") == info["annotations"], "Annotations")
    versions = {
        pkg: version(pkg)
        for pkg in (
            "numpy",
            "Pillow",
            "pycocotools",
            "onnx",
            "onnxruntime-gpu",
            "tensorrt",
        )
    }
    run.mkdir(parents=True)
    write_json(
        run / "identity.json",
        dict(
            revision=revision,
            sources=sources,
            python=platform.python_version(),
            versions=versions,
            manifest=digest("manifest.json"),
            binary=digest("filter-80.so"),
            decoder=digest("val_nms.so"),
            artifacts={name: known[name] for name in files},
            tf32=os.getenv("NVIDIA_TF32_OVERRIDE"),
            configurations=list(SETTINGS),
        ),
    )


def assignment(run, pilot=False):
    identity = json.loads((run / "identity.json").read_text())
    require(
        identity["manifest"] == digest("manifest.json")
        and identity["decoder"] == digest("val_nms.so")
        and identity["sources"] == source_files(),
        "Run identity changed",
    )
    info = json.loads(Path("manifest.json").read_text())
    require(info["annotations"] == digest("instances_val2017.json"), "GT changed")
    images = info["images"]
    require(
        len(images) == len({item["id"] for item in images}) == 5000, "Image manifest"
    )
    return images[:64] if pilot else images


def shards(images, length=200):
    require(len(images) % 4 == length % 4 == 0, "Incomplete batch")
    for start in range(0, len(images), length):
        yield start, images[start : start + length]


def winners(raw, active):
    require(
        raw.dtype == np.float32
        and raw.ndim == 2
        and raw.shape[1] == LOCATIONS
        and 1 <= active <= raw.shape[0] - 4 <= 80
        and np.isfinite(raw).all(),
        "Invalid output",
    )
    require(
        raw[2:4].min() >= 0 and raw[4:].min() >= 0 and raw[4:].max() <= 1,
        "Invalid boxes or scores",
    )
    values = raw[4 : 4 + active]
    labels = values.argmax(axis=0).astype(np.uint8)
    return np.vstack([raw[:4], values.max(axis=0)]), labels


def replay(dense, labels, cutoff=0.15):
    locations = np.flatnonzero(dense[4] >= np.float32(cutoff))
    rows = np.empty((len(locations), 7), np.float32)
    rows[:, 0], rows[:, 1] = locations, labels[locations]
    rows[:, 2], rows[:, 3:] = dense[4, locations], dense[:4, locations].T
    return rows


def packed(rows):
    return np.concatenate(rows), np.cumsum([0] + [len(item) for item in rows])


def save_shard(path, ids, data):
    require(len(data) == len(ids) == len(set(ids)), "Incomplete records")
    dense, labels, direct, final, raw = zip(*data, strict=True)
    rows, offsets = packed(direct)
    kept, ends = packed(final)
    np.savez(
        path,
        ids=ids,
        dense=dense,
        labels=labels,
        rows=rows,
        offsets=offsets,
        kept=kept,
        ends=ends,
        raw=raw,
    )


def checked(path, items):
    with np.load(path) as source:
        values = dict(source)
    ids = [item["id"] for item in items]
    require(
        values["ids"].tolist() == ids and len(set(ids)) == len(items),
        f"Coverage {path}",
    )
    require(
        values["dense"].shape == (len(items), 5, LOCATIONS)
        and values["labels"].shape == (len(items), LOCATIONS),
        path,
    )
    for index, number in enumerate(ids):
        start, stop = values["offsets"][index : index + 2]
        first, last = values["ends"][index : index + 2]
        rows, kept = values["rows"][start:stop], values["kept"][first:last]
        dense, labels = values["dense"][index], values["labels"][index]
        test = replay(dense, labels)
        require(
            np.array_equal(rows, test) and np.array_equal(kept, nms(test)),
            f"Parity {path} {number}",
        )
        yield number, dense, labels, rows, kept


def verify_shard(folder, run, items, names):
    stamp = json.loads((folder / "seal.json").read_text())
    require(
        stamp["identity"] == digest(run / "identity.json")
        and stamp["ids"] == [item["id"] for item in items],
        folder,
    )
    require(
        set(stamp["hashes"])
        == set(names)
        == {path.name for path in folder.glob("*.npz")},
        folder,
    )
    for name, sha in stamp["hashes"].items():
        require(digest(folder / name) == sha, folder / name)
    diagnostics = stamp.get("diagnostics", {})
    expected = (
        {
            f"{Path(name).stem}-{index}.npy"
            for name in names
            for index in range(min(64, len(items)))
        }
        if stamp.get("start") == 0
        else set()
    )
    require(
        expected == set(diagnostics) == {path.name for path in folder.glob("*.npy")},
        folder,
    )
    for name, sha in diagnostics.items():
        require(digest(folder / name) == sha, folder / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inputs", "init"])
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("revision", nargs="?")
    args = parser.parse_args()
    if args.action == "inputs":
        inputs()
    else:
        require(args.run and args.revision, "Run and revision required")
        initialize(args.run, args.revision)
