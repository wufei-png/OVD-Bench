"""Publish the sealed deployment holdout without exposing infrastructure details."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_generations import MANIFEST, inspect_pair
from deployment_run import audit, verdict
from deployment_timing import traffic
from generation_review import public_row, validate_pair
from generation_run import CASES, TAGS
from paired import digest, hashed, require, table, write_json


def read(path):
    return json.loads(path.read_text())


def publish(row):
    result = public_row(row)
    result["deployment"] = " ".join(row["deployment"])
    result["offending"] = json.dumps(row["offending"], separators=(",", ":"))
    for floor in ("0.15", "0.001"):
        data = row["floors"][floor]
        for key in ("union", "maximum", "final_box", "final_score", "reordered"):
            result[key + "_" + floor] = data[key]
        for key in ("lost", "gained"):
            result["candidate_" + key + "_" + floor] = " ".join(
                f"{anchor}/{label}" for anchor, label in data[key]
            )
        result["gt_" + floor] = (
            json.dumps(data["gt"], sort_keys=True, separators=(",", ":"))
            if "gt" in data
            else ""
        )
    return result


def exceptions(pilot, records, items):
    from pycocotools.coco import COCO

    truth = COCO("instances_val2017.json")
    first = {}
    for row in records:
        for reason in row["failures"] + row["deployment"]:
            first.setdefault(f"first-{row['tag']}-{reason}.npz", row)
    require(
        set(first) == {path.name for path in pilot.glob("first-*.npz")},
        "Missing exception",
    )
    outputs = {}
    for name, row in sorted(first.items()):
        with np.load(pilot / name) as data:
            item = items[row["image"]]
            require(
                json.loads(str(data["metadata"])) == row
                and hashed(data["image"]) == item["tensor"],
                name,
            )
            before = data["native"], data.get("native_ranked")
            after = data["exported"], data.get("ranked")
            require(
                hashed(after[0] if after[1] is None else after[1]) == row["output"],
                name,
            )
            stats = inspect_pair(before, after)
            audit(stats, before, after, item, row["case"], truth=truth)
            for field in ("box", "score", "floors", "offending", "decisions"):
                require(json.loads(json.dumps(stats[field])) == row[field], field)
            label, anchor = row["score_index"]
            channel, location = row["box_index"]
            outputs[name] = dict(
                image=row["image"],
                case=row["case"],
                sha256=digest(pilot / name),
                peak_box_index=[channel, location],
                coordinates=[
                    float(raw[channel, location]) for raw in (before[0], after[0])
                ],
                peak_score_index=[label, anchor],
                scores=[float(raw[4 + label, anchor]) for raw in (before[0], after[0])],
            )
    return outputs


def review(folder, output):
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = read(Path("manifest.json"))
    require(digest("instances_val2017.json") == manifest["annotations"], "GT digest")
    items = manifest["images"][64:128]
    pilot = folder / "pilot"
    records = [
        read(pilot / f"{tag}-{item['id']}-{case}.json")
        for tag in reversed(TAGS)
        for item in items
        for case in CASES
    ]
    status = verdict(records, items)
    holdout = read(folder / "holdout.json")
    require(
        holdout
        == dict(**status, bound=128, seal=digest(folder.parent / "freeze.sha256")),
        "Verdict",
    )
    if status["deployment"]:
        require(
            not any(
                (folder / name).exists()
                for name in ("quality", "timing.jsonl", "complete.json")
            ),
            "Rejected collection",
        )
    for row in records:
        validate_pair(row)
        for inverse in row.get("inverse", []):
            validate_pair(inverse)
    bound = read(folder / "binding.json")
    expected = {
        (row["tag"], row["image"]): row for row in records if row["case"] == "all"
    }
    for entry in bound:
        row = expected.pop((entry["tag"], entry["image"]))
        require(
            entry["output"] == row["output"]
            and entry["count"] == row["decisions"]["0.15"]["counts"][1],
            "Binding drift",
        )
        require(entry["host_bytes"] == entry["count"] * 28, "Final size")
        raw, estimate = traffic(entry["tag"], entry["candidates"], entry["host_bytes"])
        require(raw == entry["raw_bytes"], "Output size")
        entry["payload_estimate"] = estimate
    require(not expected, "Binding coverage")
    counterexamples = exceptions(pilot, records, {item["id"]: item for item in items})
    output.mkdir(exist_ok=True, parents=True)
    table(output / "cases.csv", map(publish, records))
    table(output / "binding.csv", bound)
    write_json(output / "holdout.json", holdout)
    write_json(output / "first.json", counterexamples)
    write_json(output / "placement.json", read(folder / "placement.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.folder, args.output)
