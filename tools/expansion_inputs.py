"""Prepare the next VOC prefix and a separate, previously exposed CPU fixture."""

import argparse
import csv
import json
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from boundary_inputs import PREFIX, WORDS, annotations, fingerprint_file, fingerprints
from paired import ROOT, digest, hashed, require, table, write_json
from verify import preprocess
from vocabulary import COCO

LABELS = (*WORDS, "person")
ARCHIVE = "a5b13ab807f50802ac4651daac9d526d0236116be4b3e09626bfc35ca1338d9a"
PUBLIC = ROOT / "results/expansion"
BOUNDARY = ROOT / "results/boundary"


def status(targets):
    if not targets:
        return "absent"
    return "eligible" if any(not g["difficult"] for g in targets) else "difficult_only"


def targets(xml, size, name, flags):
    old = annotations(xml, size)
    root = ET.fromstring(xml)
    require(root.findtext("filename") == name + ".jpg", name)
    result = []
    for index, obj in enumerate(root.findall("object")):
        label = obj.findtext("name")
        if label not in LABELS:
            continue
        difficult = int(obj.findtext("difficult"))
        x, y, r, b = [
            int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")
        ]
        require(
            difficult in (0, 1) and 1 <= x <= r <= size[0] and 1 <= y <= b <= size[1],
            (name, index),
        )
        result.append(
            dict(
                index=index,
                category=LABELS.index(label) + 1,
                box=[x - 1, y - 1, r, b],
                difficult=difficult,
            )
        )
    require([g for g in result if g["category"] <= 6] == old, "old mapping")
    for category, label in enumerate(LABELS, 1):
        group = status([g for g in result if g["category"] == category])
        expected = dict(absent=-1, difficult_only=0, eligible=1)[group]
        require(flags[label][name] == expected, (name, label, group))
    return result


def coco_hashes(coco, identity):
    path = coco / "manifest.json"
    require(digest(path) == identity["manifest"], "COCO manifest")
    images = json.loads(path.read_text())["images"]
    require(len(images) == 5000, "COCO size")
    paths = [coco / "val2017" / i["file_name"] for i in images]
    seen = set()
    with ThreadPoolExecutor(8) as pool:
        for item, (raw, rgb, _) in zip(
            images, pool.map(fingerprint_file, paths), strict=True
        ):
            require(item["jpeg"] == raw, item["file_name"])
            seen.update((raw, rgb))
    return seen


def sample(voc, seen, out, cpu):
    ids = voc.read(PREFIX + "ImageSets/Main/test.txt").decode().split()
    require(len(ids) == len(set(ids)) == 4952, "VOC test")
    with (BOUNDARY / "sample.csv").open() as source:
        previous = list(csv.DictReader(source))
    require(len(previous) == 256, "previous size")
    flags = {}
    for label in LABELS:
        data = voc.read(PREFIX + "ImageSets/Main/" + label + "_test.txt")
        flags[label] = {
            k: int(v) for k, v in (line.split() for line in data.decode().splitlines())
        }
        require(flags[label].keys() == set(ids), label)
    images, excluded = [], []
    prefix = 0
    for name in sorted(
        ids, key=lambda s: (hashed(("ovd-boundary-v1/" + s).encode()), s)
    ):
        require(len(name) == 6 and name.isdigit(), name)
        data = voc.read(PREFIX + "JPEGImages/" + name + ".jpg")
        raw, rgb, size = fingerprints(data)
        if raw in seen or rgb in seen:
            excluded.append(dict(id=name, jpeg=raw, rgb=rgb))
            continue
        seen.update((raw, rgb))
        xml = voc.read(PREFIX + "Annotations/" + name + ".xml")
        if prefix < len(previous):
            row = previous[prefix]
            require(
                (name, raw, rgb, hashed(xml))
                == tuple(row[k] for k in ("image", "jpeg", "rgb", "xml")),
                name,
            )
            prefix += 1
            if not cpu:
                continue
        path = out / (name + ".jpg")
        path.write_bytes(data)
        gt = targets(xml, size, name, flags)
        images.append(
            dict(
                id=name,
                width=size[0],
                height=size[1],
                jpeg=raw,
                rgb=rgb,
                xml=hashed(xml),
                tensor=hashed(preprocess(path)),
                gt=gt,
            )
        )
        if len(images) == (64 if cpu else 512):
            break
    require(len(images) == (64 if cpu else 512), "sample size")
    index = 0
    for item in sorted(images, key=lambda i: i["id"]):
        for gt in item["gt"]:
            index += 1
            gt["id"] = index
    return dict(
        words=LABELS, archive=ARCHIVE, images=images, excluded=excluded, cpu=cpu
    )


def support(item):
    row = dict(
        image=item["id"], **{k: item[k] for k in ("jpeg", "rgb", "xml", "tensor")}
    )
    for category, label in enumerate(LABELS, 1):
        group = [g for g in item["gt"] if g["category"] == category]
        row[label] = sum(1 - g["difficult"] for g in group)
        row[label + "_difficult"] = len(group) - row[label]
    row["old"] = status([g for g in item["gt"] if g["category"] <= 6])
    row["new"] = status([g for g in item["gt"] if g["category"] == 7])
    return row


def prepare(coco, archive, stage, world, out, cpu):
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    pinned = json.loads((BOUNDARY / "inputs.json").read_text())
    require(
        digest(archive) == ARCHIVE
        and digest(world) == identity["artifacts"]["world.npy"],
        "source",
    )
    out.mkdir()
    for name in ("s.onnx", "s-tap.onnx", "bank.npy", "tokens.npy"):
        require(digest(stage / name) == pinned[name], name)
    for name in ("s.onnx", "s-tap.onnx"):
        shutil.copyfile(stage / name, out / name)
    rows = np.load(world)[0, [COCO.index(w) for w in LABELS]]
    control = np.load(stage / "bank.npy")
    require(
        rows.dtype == np.float32
        and hashed(rows[:6]) == hashed(control[:6])
        and np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5),
        "bank",
    )
    np.save(out / "bank.npy", rows)
    np.save(out / "control.npy", control)
    tokens = np.load(stage / "tokens.npy")
    tokens[6, :3] = [49406, 2533, 49407]
    np.save(out / "tokens.npy", tokens)
    seen = coco_hashes(coco, identity)
    with ZipFile(archive) as voc:
        manifest = sample(voc, seen, out, cpu)
    write_json(out / "voc.json", manifest)
    table(out / "sample.csv", map(support, manifest["images"]))
    files = [
        "s.onnx",
        "s-tap.onnx",
        "bank.npy",
        "control.npy",
        "tokens.npy",
        "voc.json",
        "sample.csv",
    ]
    write_json(out / "inputs.json", {k: digest(out / k) for k in files})
    print("images", len(manifest["images"]), "exclusions", manifest["excluded"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("coco", "archive", "stage", "world", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--cpu", action="store_true", help="first 64 prior VOC images only"
    )
    prepare(**vars(parser.parse_args()))
