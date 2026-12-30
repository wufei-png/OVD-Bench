"""Annotation-only audit of a proposed independent VOC development sample."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from boundary_inputs import PREFIX, fingerprints
from expansion_inputs import ARCHIVE, BOUNDARY, PUBLIC, coco_hashes
from paired import ROOT, digest, hashed, require, table
import json

OLD = ("dog", "bicycle", "horse", "car", "cat", "bus")
NEW = ("motorbike", "train", "sheep")


def prepare(coco, archive, out):
    require(digest(archive) == ARCHIVE, "VOC archive")
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    seen = coco_hashes(coco, identity)
    prior = set()
    for path in (BOUNDARY / "sample.csv", PUBLIC / "sample.csv"):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                prior.add(row["image"])
                seen.update((row["jpeg"], row["rgb"]))
    with ZipFile(archive) as voc:
        ids = voc.read(PREFIX + "ImageSets/Main/test.txt").decode().split()
        flags = {}
        for word in OLD + NEW:
            flags[word] = dict(
                line.split()
                for line in voc.read(PREFIX + f"ImageSets/Main/{word}_test.txt")
                .decode()
                .splitlines()
            )
        rows = []
        for name in sorted(
            ids, key=lambda s: (hashed(("ovd-boundary-v1/" + s).encode()), s)
        ):
            if name in prior:
                continue
            jpg, rgb, _ = fingerprints(voc.read(PREFIX + f"JPEGImages/{name}.jpg"))
            if jpg in seen or rgb in seen:
                continue
            seen.update((jpg, rgb))
            rows.append(
                dict(
                    image=name,
                    jpeg=jpg,
                    rgb=rgb,
                    **{w: int(flags[w][name]) for w in OLD + NEW},
                )
            )
            if len(rows) == 512:
                break
    require(len(rows) == 512, "development size")
    table(out, rows)
    for w in NEW:
        print(
            w,
            Counter(r[w] for r in rows),
            "cooccur",
            sum(r[w] == 1 and any(r[k] == 1 for k in OLD) for r in rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("coco", "archive", "out"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
