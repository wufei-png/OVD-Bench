"""Publish compact v1.18 tables from the sealed collection and replay outputs."""

import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from padding_study import CHANNEL_IDS
from paired import ROOT, digest, require, table, write_json


def read(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in fields)].append(row)
    return groups


def block_summary(output):
    objects = read(output / "objects.csv")
    sample = [row["image"] for row in read(ROOT / "results/paired/images.csv")][:64]
    selected = {
        row["image"]
        for row in objects
        if (int(row["loc_0000"]) >= 0) != (int(row["loc_1111"]) >= 0)
    }
    require(
        len(selected) == 133 and len(selected.intersection(sample)) == 1, "Selection"
    )
    summary = []
    local = read(output / "local.csv")
    for label, ids in (("D64", set(sample)), ("events", selected)):
        for block, bit in zip(("12", "15", "18", "21"), (8, 4, 2, 1), strict=True):
            rows = [
                row for row in local if row["image"] in ids and row["block"] == block
            ]
            require(len(rows) == 8 * len(ids), "Matched toggle coverage")
            baseline = [row for row in rows if row["base"] == "0000"]
            require(len(baseline) == len(ids), "Masked baseline")
            for (iou,), entries in group(objects, "iou").items():
                cases = [row for row in entries if row["image"] in ids]
                changes = []
                for row in cases:
                    hits = [int(row[f"loc_{index:04b}"]) >= 0 for index in range(16)]
                    changes.append(
                        dict(
                            endpoint=hits[0] != hits[15],
                            intermediate_only=hits[0] == hits[15]
                            and len(set(hits)) > 1,
                            alone=hits[bit] != hits[0],
                            last=hits[15 - bit] != hits[15],
                            alone_endpoint=hits[bit] == hits[15] != hits[0],
                            required_endpoint=hits[0] != hits[15]
                            and all(
                                hits[index] == hits[0]
                                for index in range(16)
                                if not index & bit
                            ),
                            any_edge=any(
                                hits[index] != hits[index | bit] for index in range(16)
                            ),
                            reversals=int(row["reversals"]) > 0,
                            interactions=int(row["interactions"]) > 0,
                        )
                    )
                summary.append(
                    dict(
                        scope=label,
                        images=len(ids),
                        block=block,
                        iou=iou,
                        gt=len(cases),
                        masked_wins=sum(int(row["wins"]) for row in baseline),
                        masked_win_images=sum(int(row["wins"]) > 0 for row in baseline),
                        toggles=len(rows),
                        winning_toggles=sum(int(row["wins"]) > 0 for row in rows),
                        **{key: sum(row[key] for row in changes) for key in changes[0]},
                    )
                )
    table(output / "blocks.csv", summary)


def agreement(rows, ids):
    for (reference, variant), pairs in group(rows, "reference", "variant").items():
        require([row["image"] for row in pairs] == ids, "Comparison order")
        yield dict(
            reference=reference,
            variant=variant,
            images=len(ids),
            **{
                "failed_" + key: sum(row[key] == "False" for row in pairs)
                for key in (
                    "byte_identical",
                    "within_tolerance",
                    "decisions_identical",
                    "candidates_identical",
                    "ranking_identical",
                    "survivors_identical",
                )
            },
            **{
                key: sum(int(row[key]) for row in pairs)
                for key in ("changed", "flips", "score_excess", "box_excess")
            },
            **{
                key: max(float(row[key]) for row in pairs)
                for key in ("score_delta", "box_delta")
            },
            first_image=next((row["image"] for row in pairs if row["first"]), None),
            first_location_channel=next(
                (row["first"] for row in pairs if row["first"]), None
            ),
        )


def costs(run, ids):
    prepare = group(read(run / "B/preparation.csv"), "name")
    for (name,), rows in group(read(run / "B/times.csv"), "name").items():
        require([row["image"] for row in rows] == ids, "Cost coverage")
        graph = "exact" if name == "exact" else "vocabulary"
        upload = json.loads((run / f"{graph}-graph.json").read_text())["uploads"][name]
        yield dict(
            name=name,
            images=len(rows),
            input_bytes=upload["bytes"],
            output_bytes=rows[0]["bytes"],
            prepare_median_us=1e6
            * np.median([float(row["seconds"]) for row in prepare[name,]]),
            bind_upload_us=1e6 * upload["seconds"],
            **{
                key + "_median_ms": 1e3 * np.median([float(row[key]) for row in rows])
                for key in ("detector", "readback")
            },
        )


def width_flips(run):
    seal = json.loads((run / "B.json").read_text())
    index = seal["names"].index
    left, right = index("mask"), index("exact")
    pairs = group(read(run / "B/comparisons.csv"), "image")
    for number in seal["ids"]:
        path = run / "B" / f"{number}.npz"
        with np.load(path) as source:
            require(
                source["id"].item() == number
                and source["names"].tolist() == seal["names"],
                number,
            )
            signatures = source["active"]
            width = None
            for row in pairs[str(number),]:
                same = (
                    signatures[index(row["reference"])]
                    == signatures[index(row["variant"])]
                )
                require(same == (row["byte_identical"] == "True"), "Active hash drift")
                if row["reference"] == "mask" and row["variant"] == "exact":
                    width = row
            require(width is not None, "Missing width pair")
            labels = source["labels"]
            changed = np.flatnonzero(labels[left] != labels[right])
            require(len(changed) == int(width["flips"]), "Flip count")
            if len(changed):
                require(digest(path) == seal["files"][f"B/{number}.npz"], number)
                dense = source["dense"]
                for location in changed:
                    yield dict(
                        image=number,
                        location=location,
                        mask_id=CHANNEL_IDS[labels[left, location]],
                        exact_id=CHANNEL_IDS[labels[right, location]],
                        mask_score=dense[left, 4, location],
                        exact_score=dense[right, 4, location],
                        image_score_delta=width["score_delta"],
                        image_box_delta=width["box_delta"],
                        within_tolerance=width["within_tolerance"],
                    )


def public_identity(identity):
    device = re.fullmatch(
        r"(Tesla T4), GPU-[0-9a-fA-F-]+, (\d+(?:\.\d+)+)", identity["device"]
    )
    require(device is not None, "Unexpected private device format")
    fields = ("blank", "numpy", "ort", "reference", "revision", "sources")
    public = {key: identity[key] for key in fields}
    public.update(device=device[1], driver=device[2])
    require("gpu-" not in json.dumps(public).lower(), "Private device identifier")
    return public


def publish(run, output):
    require(not output.resolve().is_relative_to(run.resolve()), "Private run tree")
    output.mkdir(parents=True, exist_ok=True)
    identity = json.loads((run / "identity.json").read_text())
    public = public_identity(identity)
    require(
        identity["reference"] == digest(ROOT / "results/paired/identity.json"),
        "Archive identity",
    )
    for path, sha in identity["sources"].items():
        require(digest(ROOT / path) == sha, path)
    evidence = {}
    for phase in ("A", "B"):
        seal = json.loads((run / f"{phase}.json").read_text())
        require(seal["identity"] == digest(run / "identity.json"), phase)
        for path, sha in seal["files"].items():
            if path.endswith(".csv"):
                require(digest(run / path) == sha, path)
                if Path(path).name not in (
                    "comparisons.csv",
                    "preparation.csv",
                    "times.csv",
                ):
                    shutil.copyfile(run / path, output / Path(path).name)
        for name, sha in json.loads((run / f"{phase}.done").read_text()).items():
            path = run / ("report-" + phase) / name
            require(digest(path) == sha, path)
            shutil.copyfile(path, output / name)
        evidence[phase] = dict(
            images=len(seal["ids"]),
            names=seal["names"],
            seconds=seal["seconds"],
            seal=digest(run / f"{phase}.json"),
            replay=digest(run / f"{phase}.done"),
        )
    for graph in (
        "shared",
        "independent",
        "probe",
        "vocabulary",
        "vocabulary-probe",
        "exact",
    ):
        info = json.loads((run / f"{graph}-graph.json").read_text())
        placement = json.loads((run / f"{graph}-placement.json").read_text())
        require(
            info["provider"]["use_tf32"] == "0"
            and "CUDAExecutionProvider" in placement.values(),
            graph,
        )
        evidence[graph] = dict(
            sha256=info["sha256"],
            gpu_nodes=list(placement.values()).count("CUDAExecutionProvider"),
            cpu_nodes=list(placement.values()).count("CPUExecutionProvider"),
            placement=digest(run / f"{graph}-placement.json"),
        )
    ids = [row["image"] for row in read(ROOT / "results/paired/images.csv")]
    require(list(map(str, seal["ids"])) == ids, "Manifest coverage")
    write_json(output / "identity.json", public)
    for name in ("audit.csv", "decoder.csv", "width.csv", "zero.csv"):
        shutil.copyfile(run / name, output / name)
    write_json(output / "evidence.json", evidence)
    block_summary(output)
    table(output / "disagreements.csv", agreement(read(run / "B/comparisons.csv"), ids))
    table(output / "costs.csv", costs(run, ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.output:
        publish(args.run, args.output)
    else:
        table(args.run / "width.csv", width_flips(args.run))
