"""D64 only. Four independent masks, one immutable encoded-blank text tensor."""

import argparse
import json
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
from pycocotools.coco import COCO

from attention import BLOCKS
from compare import gpu
from mask_export import add_mask, block_masks
from padding_run import Detector
from padding_study import (
    active_rows,
    hull_check,
    inherited_effect,
    local_effect,
    observe,
    prepare_feed,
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

ARMS = ("0000", "1000", "0111", "1111")
ENDS = ("0000", "1111")
EDGES = (("0000", "1000"), ("0111", "1111"), ("0000", "0111"), ("1000", "1111"))
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
PUBLIC = ROOT / "results/invariance"


def read(path):
    return json.loads(path.read_text())


def order(index):
    return tuple(ARMS["ABCD".index(letter)] for letter in ORDER[index % 4])


def feeds(text):
    ordinary = {arm: dict(text=text, **block_masks(5, arm)) for arm in ARMS}
    shared = {arm: dict(text=text, keep=ordinary[arm]["keep_12"]) for arm in ENDS}
    return shared, ordinary


def reference(run, archive):
    evidence = read(PUBLIC / "evidence.json")
    require(digest(run / "B.json") == evidence["B"]["seal"], "B seal")
    seal = read(run / "B.json")
    require(digest(run / "identity.json") == seal["identity"], "B identity")
    identity = read(run / "identity.json")
    require(digest(archive / "identity.json") == identity["reference"], "A1 identity")
    for name, sha in identity["sources"].items():
        require(digest(ROOT / name) == sha, name)
    sample = assignment(archive, pilot=True)
    require(
        len(sample) == 64 and seal["ids"][:64] == [item["id"] for item in sample], "D64"
    )
    for item in sample:
        name = f"B/{item['id']}.npz"
        require(digest(run / name) == seal["files"][name], name)
    return sample, seal


def validate_text(run, archive, blank_file):
    identity = read(run / "identity.json")
    require(digest(blank_file) == identity["blank"], "Blank payload")
    artifacts = read(archive / "identity.json")["artifacts"]
    for name in ("world.npy", "world.onnx", "world-mask.onnx"):
        require(digest(name) == artifacts[name], name)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    with np.load(blank_file) as payload:
        active = active_rows(np.load("world.npy"), truth.cats)
        text = prepare_feed("empty", active, payload["embeddings"])["text"]
    require(
        hashed(text)
        == "6b6d344a74af7cacfecffe04f0626e8e642af537384f36b340f68ef2c804c857",
        "Archived Empty text",
    )
    require(
        hashed(text[:, :5])
        == "4ba102eef38306f679f7abeca5aca8acb385230f3c815ef5fa99b998fb32833d",
        "Active rows",
    )
    text.setflags(write=False)
    return text


def effects(probes):
    for left, right in EDGES:
        for index, block in enumerate(BLOCKS):
            section = slice(index * 4, index * 4 + 4)
            before, after = probes[left][section], probes[right][section]
            require(
                all(np.isfinite(array).all() for array in (*before, *after)),
                "Nonfinite probe",
            )
            local = left[index] != right[index] and left[:index] == right[:index]
            if local:
                local_effect(before, after, 5)
            elif left[:index] == right[:index]:
                require(
                    all(
                        np.array_equal(first, last)
                        for first, last in zip(before, after, strict=True)
                    ),
                    "Upstream drift",
                )
            inherited = {}
            if left[index] == right[index] == "0" and left[:index] != right[:index]:
                inherited = inherited_effect(before, after, 5)
            for arm, taps in ((left, before), (right, after)):
                active = 80 if arm[index] == "1" else 5
                require(
                    np.array_equal(taps[0][..., :active].max(-1), taps[1]),
                    "Effective maximum",
                )
            yield dict(
                left=left,
                right=right,
                block=block,
                local=local,
                wins0=hull_check(before[0], 5)["wins"],
                wins1=hull_check(after[0], 5)["wins"],
                active_delta=float(abs(after[0][..., :5] - before[0][..., :5]).max()),
                maximum_delta=float(abs(after[1] - before[1]).max()),
                gate_delta=float(abs(after[2] - before[2]).max()),
                feature_delta=float(abs(after[3] - before[3]).max()),
                eligible=inherited.get("eligible"),
                changed=inherited.get("changed"),
            )


def capture(index, number, nets, run, names):
    shared, ordinary, probe = nets
    raw = {arm: ordinary.infer(arm, 5)[0] for arm in order(index)}
    for array in raw.values():
        winners(array, 5)
    checks, taps = [], {}
    with np.load(run / "B" / f"{number}.npz") as saved:
        require(
            saved["id"].item() == number and saved["names"].tolist() == names, number
        )
        for arm in ARMS:
            full, active = hashed(raw[arm]), hashed(raw[arm][:9])
            common = archived = None
            if arm in ENDS:
                common = hashed(shared.infer(arm, 5)[0])
                require(common == full, f"Shared {number} {arm}")
                archived = (
                    saved["active"][names.index("mask")]
                    if arm == "0000"
                    else saved["raw"][names.index("empty")]
                )
                require(
                    archived == (active if arm == "0000" else full),
                    f"Archive {number} {arm}",
                )
            observed, taps[arm], *_ = probe.infer(arm, 5)
            require(hashed(observed) == full, f"Probe {number} {arm}")
            checks.append(
                dict(
                    image=number,
                    arm=arm,
                    position=order(index).index(arm) + 1,
                    full=full,
                    active=active,
                    shared=common,
                    archive=archived,
                    probe=hashed(observed),
                )
            )
    return (
        np.stack([raw[arm][:9] for arm in ARMS]),
        checks,
        [dict(image=number, **row) for row in effects(taps)],
    )


def collect(output, run, archive, blank, revision, device):
    from backends import upload

    start = perf_counter()
    output.mkdir()
    items, seal = reference(run, archive)
    require(
        ort.__version__ == "1.20.2"
        and device.startswith("Tesla T4, ")
        and device.endswith(", 570.133.07"),
        "Runtime",
    )
    text = validate_text(run, archive, blank)
    write_json(
        output / "private.json",
        dict(
            device=device,
            revision=revision,
            ort=ort.__version__,
            text=hashed(text),
            reference=digest(run / "B.json"),
            sources={
                name: digest(ROOT / name)
                for name in (
                    "EMPTY.md",
                    "tools/blank_run.py",
                    "tools/blank_report.py",
                    "tools/empty_replay.py",
                )
            },
        ),
    )
    image = gpu(np.zeros((1, 3, 1280, 1280), np.float32))
    shared, split = feeds(text)
    model = add_mask(onnx.load("world.onnx"), independent=True)
    nets = (
        Detector(output, "shared", onnx.load("world-mask.onnx"), image, shared),
        Detector(output, "independent", model, image, split),
        Detector(output, "probe", observe(model), image, split),
    )
    evidence = read(PUBLIC / "evidence.json")
    for net in nets:
        meta = read(output / f"{net.name}-graph.json")
        require(meta["sha256"] == evidence[net.name]["sha256"], net.name)
        require(
            meta["provider"] == read(run / f"{net.name}-graph.json")["provider"],
            "Provider",
        )
    print("Verified inputs and graphs", flush=True)
    bridge, traces = [], []
    for index, item in enumerate(items):
        number = item["id"]
        upload(image, load_image(item))
        try:
            planes, checks, rows = capture(index, number, nets, run, seal["names"])
        except ValueError as error:
            failures = [str(error)]
            for attempt in range(2):
                try:
                    replayed = capture(index, number, nets, run, seal["names"])
                    np.save(output / f"retry-{number}-{attempt}.npy", replayed[0])
                    failures.append("passed")
                except ValueError as repeated:
                    failures.append(str(repeated))
            write_json(output / "failure.json", dict(image=number, attempts=failures))
            raise
        if index == 0:
            for net in nets:
                require(
                    digest(output / f"{net.name}-placement.json")
                    == evidence[net.name]["placement"],
                    "Placement",
                )
        bridge.extend(checks)
        traces.extend(rows)
        np.save(output / f"{number}.npy", planes)
        if (index + 1) % 8 == 0:
            print(index + 1, round(perf_counter() - start, 2), flush=True)
    table(output / "bridge.csv", bridge)
    table(output / "effects.csv", traces)
    files = {path.name: digest(path) for path in output.iterdir()}
    write_json(
        output / "seal.json",
        dict(
            files=files,
            ids=[item["id"] for item in items],
            arms=ARMS,
            seconds=perf_counter() - start,
        ),
    )
    print("Sealed D64", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "run", "archive", "blank"):
        parser.add_argument(name, type=Path)
    parser.add_argument("revision")
    parser.add_argument("device")
    collect(**vars(parser.parse_args()))
