"""Collect only the two ORT deployments, independently of rejected native parity."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_generations import MANIFEST
from deployment_run import seal
from generation_run import TAGS, collect, device, guard, open_pair, placement
from paired import digest, load_image, require, write_json
from path_b import Filter


def run(folder):
    from compare import gpu

    folder.mkdir()
    identity = device()
    frozen = seal()
    manifest = json.loads(Path("manifest.json").read_text())
    items = manifest["images"]
    require(
        digest("manifest.json") == MANIFEST
        and digest("instances_val2017.json") == manifest["annotations"]
        and len(items) == len({item["id"] for item in items}) == 5000,
        "Endpoint inputs",
    )
    texts = {tag: np.load(tag + "-80.npy") for tag in TAGS}
    for text in texts.values():
        require(
            text.shape == (1, 80, 512)
            and text.dtype == np.float32
            and np.isfinite(text).all(),
            "Text",
        )
    host = load_image(items[0])
    profiles = {
        tag: placement(tag + ".onnx", dict(images=host, text=texts[tag]))
        for tag in TAGS
    }
    write_json(folder / "placement.json", profiles)
    nets = open_pair(gpu(host), texts)
    with Filter(80) as workspace:
        guard()
        collect(folder, items, nets, workspace)
    require(device() == identity and seal() == frozen, "Environment changed")
    write_json(
        folder / "endpoint.json",
        dict(seal=frozen, device=identity, complete=digest(folder / "complete.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
