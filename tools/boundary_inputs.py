"""Prepare disjoint VOC inputs and the shared World prompt bank."""

import argparse
import io
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from paired import ROOT, digest, hashed, require
from verify import preprocess
from vocabulary import COCO

WORDS = ("dog", "bicycle", "horse", "car", "cat", "bus")
PREFIX = "VOCdevkit/VOC2007/"


def fingerprints(data):
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        return hashed(data), hashed(rgb.tobytes()), rgb.size


def fingerprint_file(path):
    return fingerprints(path.read_bytes())


def bank(folder, blank, out):
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    for name in ("world.npy", "world-mask.onnx"):
        require(digest(folder / name) == identity["artifacts"][name], name)
    require(
        digest(blank)
        == "fb6241d5bf71bdbff6e0478375a34303b92e3a9872f4a83f92003d349b2f124f",
        "blank",
    )
    rows = np.load(folder / "world.npy")[0, [COCO.index(w) for w in WORDS]]
    rows = np.vstack((rows, np.load(blank)["embeddings"][0]))
    require(
        rows.dtype == np.float32
        and rows.shape == (7, 512)
        and np.allclose(np.linalg.norm(rows, axis=1), 1, atol=1e-5),
        "prompts",
    )
    np.save(out / "bank.npy", rows)


def annotations(xml, size):
    root = ET.fromstring(xml)
    require(
        tuple(int(root.findtext("size/" + k)) for k in ("width", "height")) == size,
        "size",
    )
    targets = []
    for index, obj in enumerate(root.findall("object")):
        name = obj.findtext("name")
        if name not in WORDS:
            continue
        x, y, r, b = [
            int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")
        ]
        require(1 <= x <= r <= size[0] and 1 <= y <= b <= size[1], "box")
        targets.append(
            dict(
                index=index,
                category=WORDS.index(name) + 1,
                box=[x - 1, y - 1, r, b],
                difficult=int(obj.findtext("difficult")),
            )
        )
    return targets


def prepare(coco, archive, out):
    manifest = json.loads((coco / "manifest.json").read_text())
    require(
        digest(coco / "manifest.json")
        == json.loads((ROOT / "results/paired/identity.json").read_text())["manifest"],
        "COCO identity",
    )
    paths = [coco / "val2017" / item["file_name"] for item in manifest["images"]]
    require(len(paths) == 5000, "COCO")
    with ThreadPoolExecutor(8) as pool:
        seen = {
            value for pair in pool.map(fingerprint_file, paths) for value in pair[:2]
        }
    print("COCO checked", len(seen), flush=True)
    images = []
    excluded = []
    with ZipFile(archive) as voc:
        ids = voc.read(PREFIX + "ImageSets/Main/test.txt").decode().split()
        require(len(ids) == len(set(ids)) == 4952, "VOC test")
        for name in sorted(
            ids, key=lambda s: (hashed(("ovd-boundary-v1/" + s).encode()), s)
        ):
            require(len(name) == 6 and name.isdigit(), name)
            data = voc.read(PREFIX + "JPEGImages/" + name + ".jpg")
            raw, rgb, size = fingerprints(data)
            if raw in seen or rgb in seen:
                excluded.append(name)
                continue
            seen.update((raw, rgb))
            xml = voc.read(PREFIX + "Annotations/" + name + ".xml")
            target = out / (name + ".jpg")
            target.write_bytes(data)
            images.append(
                dict(
                    id=name,
                    width=size[0],
                    height=size[1],
                    jpeg=raw,
                    rgb=rgb,
                    tensor=hashed(preprocess(target)),
                    xml=hashed(xml),
                    gt=annotations(xml, size),
                )
            )
            if len(images) == 256:
                break
    number = 0
    for item in sorted(images, key=lambda i: i["id"]):
        for gt in item["gt"]:
            number += 1
            gt["id"] = number
    require(len(images) == 256, "sample")
    (out / "voc.json").write_text(
        json.dumps(
            dict(
                words=WORDS, archive=digest(archive), images=images, excluded=excluded
            ),
            sort_keys=True,
        )
        + "\n"
    )
    print("targets", number, "excluded", excluded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("coco", "archive", "folder", "blank", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    bank(args.folder, args.blank, args.out)
    prepare(args.coco, args.archive, args.out)
