"""Collect only the four ordinary encoded-blank arms after D64."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort

from blank_run import (
    ARMS,
    PUBLIC,
    Detector,
    add_mask,
    feeds,
    gpu,
    order,
    read,
    reference,
    validate_text,
)
from paired import (
    ROOT,
    assignment,
    digest,
    hashed,
    load_image,
    require,
    table,
    winners,
    write_json,
)

FROZEN = (
    "BLANK_PROTOCOL.md",
    "tools/blank_extend.py",
    "tools/blank_rules.py",
    "tools/blank_run.py",
)
D64 = ROOT / "results/blank/evidence.json"


def check_inputs(run, archive, pilot):
    sample, baseline = reference(run, archive)
    items = assignment(archive)
    require(baseline["ids"] == [item["id"] for item in items], "Full manifest")
    evidence = read(D64)
    require(digest(pilot / "seal.json") == evidence["seal"], "D64 archive")
    seal = read(pilot / "seal.json")
    require(
        seal["ids"] == [item["id"] for item in sample]
        and seal["arms"] == list(ARMS)
        and evidence["reference"] == digest(run / "B.json"),
        "D64 identity",
    )
    for name, sha in seal["files"].items():
        require(digest(pilot / name) == sha, name)
    for name, sha in read(pilot / "private.json")["sources"].items():
        require(digest(ROOT / name) == sha, name)
    return items, baseline


def verify_graph(output, pilot, placement=True):
    expected = read(PUBLIC / "evidence.json")["independent"]
    actual = read(output / "independent-graph.json")
    original = read(pilot / "independent-graph.json")
    require(
        actual["sha256"] == original["sha256"] == expected["sha256"]
        and actual["provider"] == original["provider"],
        "Graph or provider drift",
    )
    for arm in ARMS:
        require(
            actual["uploads"][arm]["hashes"] == original["uploads"][arm]["hashes"],
            "Text or mask drift",
        )
    if placement:
        require(
            digest(output / "independent-placement.json") == expected["placement"],
            "Placement",
        )


def payload(run, number, baseline):
    relative = f"B/{number}.npz"
    path = run / relative
    require(digest(path) == baseline["files"][relative], relative)
    return path


def collect(output, run, archive, pilot, blank, revision, device):
    from backends import upload

    start = perf_counter()
    output.mkdir()
    items, baseline = check_inputs(run, archive, pilot)
    require(
        ort.__version__ == "1.20.2"
        and device.startswith("Tesla T4, ")
        and device.endswith(", 570.133.07"),
        "Runtime",
    )
    text = validate_text(run, archive, blank)
    require(hashed(text) == read(D64)["text"], "D64 text")
    write_json(
        output / "private.json",
        dict(
            device=device,
            revision=revision,
            ort=ort.__version__,
            text=hashed(text),
            reference=digest(run / "B.json"),
            pilot=digest(pilot / "seal.json"),
            sources={name: digest(ROOT / name) for name in FROZEN},
        ),
    )
    image = gpu(np.zeros((1, 3, 1280, 1280), np.float32))
    model = add_mask(onnx.load("world.onnx"), independent=True)
    net = Detector(output, "independent", model, image, feeds(text)[1])
    verify_graph(output, pilot, False)
    checks = []
    files = {}
    names = baseline["names"]
    for index, item in enumerate(items[64:], 64):
        number = item["id"]
        with np.load(payload(run, number, baseline)) as saved:
            require(
                saved["id"].item() == number and saved["names"].tolist() == names,
                number,
            )
            expected = {
                "0000": saved["active"][names.index("mask")],
                "1111": saved["raw"][names.index("empty")],
            }
        upload(image, load_image(item))
        planes = {}
        for position, arm in enumerate(order(index), 1):
            raw, _, elapsed, _ = net.infer(arm, 5)
            if index == 64 and position == 1:
                verify_graph(output, pilot)
            winners(raw, 5)
            planes[arm] = raw[:9].copy()
            active = hashed(planes[arm])
            full = hashed(raw) if arm == "1111" else None
            if arm in expected:
                require((full or active) == expected[arm], f"Endpoint {number}/{arm}")
            checks.append(
                dict(
                    image=number,
                    arm=arm,
                    position=position,
                    active=active,
                    full=full,
                    archive=expected.get(arm),
                    seconds=elapsed,
                )
            )
        path = output / f"{number}.npy"
        np.save(path, np.stack([planes[arm] for arm in ARMS]))
        files[path.name] = digest(path)
        if index == 64 or (index + 1) % 100 == 0:
            print(
                index + 1 - 64, "of 4936", round(perf_counter() - start, 2), flush=True
            )
    require(len(checks) == 19744, "Call coverage")
    table(output / "bridge.csv", checks)
    for name in (
        "private.json",
        "bridge.csv",
        "independent-graph.json",
        "independent-placement.json",
    ):
        files[name] = digest(output / name)
    write_json(
        output / "seal.json",
        dict(
            ids=[item["id"] for item in items[64:]],
            arms=ARMS,
            files=files,
            seconds=perf_counter() - start,
        ),
    )
    print("Sealed R4936", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "run", "archive", "pilot", "blank"):
        parser.add_argument(name, type=Path)
    parser.add_argument("revision")
    parser.add_argument("device")
    collect(**vars(parser.parse_args()))
