"""Rebuild the D64 gate from per-case logs, bound outputs and saved exceptions."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_generations import BOX_ATOL, MANIFEST, SCORE_ATOL, inspect_pair
from generation_run import CASES, TAGS, verify_records
from paired import digest, hashed, require, table, write_json


def validate_pair(row):
    failures = set(row["failures"])
    numeric = row["box"] > BOX_ATOL or row["score"] > SCORE_ATOL
    require(numeric == ("numeric" in failures), "Numeric status")
    for cutoff in ("0.15", "0.001"):
        decision = row["decisions"][cutoff]
        left, right = decision["counts"]
        lost, gained = decision["lost"], decision["gained"]
        require(left - len(lost) == right - len(gained) >= 0, "Decision counts")
        require(
            bool(lost or gained) == (f"decision_{cutoff}" in failures),
            "Decision status",
        )


def summarize(rows):
    for row in rows:
        validate_pair(row)
        if row["case"] == "reverse":
            require(len(row["inverse"]) == 2, "Missing remap")
            for inverse in row["inverse"]:
                validate_pair(inverse)
        if row["case"] == "edit":
            require(len(row["edit"]) == 2, "Missing edit")
    result = dict(calls=len(rows))
    for key, limit in (("box", BOX_ATOL), ("score", SCORE_ATOL)):
        worst = max(rows, key=lambda row: row[key])
        failed = [row for row in rows if row[key] > limit]
        result[key] = dict(
            maximum=worst[key],
            image=worst["image"],
            case=worst["case"],
            index=worst[key + "_index"],
            failed=len(failed),
            failed_images=len({row["image"] for row in failed}),
        )
    for cutoff in ("0.15", "0.001"):
        changed = [row for row in rows if "decision_" + cutoff in row["failures"]]
        result[cutoff] = dict(
            changed=len(changed),
            changed_images=len({row["image"] for row in changed}),
            numeric_and_changed=sum("numeric" in row["failures"] for row in changed),
            lost=sum(len(row["decisions"][cutoff]["lost"]) for row in changed),
            gained=sum(len(row["decisions"][cutoff]["gained"]) for row in changed),
        )
    if "cap_scores" in rows[0]:
        result.update(
            cap_changes=sum(bool(row["cap_swaps"]) for row in rows),
            cap_pairs=sum(row["cap_swaps"] for row in rows),
            exported_ties=sum(row["cap_multiplicity"][1] > 1 for row in rows),
        )
    return result


def public_row(record):
    result = {
        key: record[key] for key in ("tag", "image", "case", "box", "score", "output")
    }
    for key in ("box", "score"):
        result[key + "_channel"], result[key + "_anchor"] = record[key + "_index"]
    for floor in ("0.15", "0.001"):
        decision = record["decisions"][floor]
        result["native_" + floor], result["exported_" + floor] = decision["counts"]
        for key in ("lost", "gained"):
            result[key + "_" + floor] = " ".join(
                f"{anchor}/{label}" for anchor, label in decision[key]
            )
    result["cap_swaps"] = record["cap_swaps"]
    result["native_ties"], result["exported_ties"] = record["cap_multiplicity"]
    result["native_cap"], result["exported_cap"] = record.get("cap_scores", ("", ""))
    result["native_edit"], result["exported_edit"] = record.get("edit", ("", ""))
    result["failures"] = " ".join(record["failures"])
    return result


def publish_trace(path, records, output_dir):
    first, *locations = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]
    failed = [row for row in records if row["tag"] == "yoloe" and row["box"] > BOX_ATOL]
    require(
        first["image"] == failed[0]["image"] and first["case"] == failed[0]["case"],
        "First failure",
    )
    require(first["cuda"]["dense_box_max"] == failed[0]["box"], "First replay")
    expected = [
        (row["image"], row["box"], row["box_index"][1])
        for row in failed
        if row["case"] == "all"
    ]
    require(
        expected == [(row["image"], row["maximum"], row["index"]) for row in locations],
        "K80 replay",
    )
    write_json(output_dir / "first.json", first)
    table(output_dir / "locations.csv", locations)


def review(folder, manifest, output_dir, diagnosis=None):
    require(digest(manifest) == MANIFEST, "Manifest")
    items = json.loads(manifest.read_text())["images"][:64]
    pilot = folder / "pilot"
    records = []
    first = {}
    for tag in TAGS:
        for item in items:
            for name in CASES:
                path = pilot / f"{tag}-{item['id']}-{name}.json"
                record = json.loads(path.read_text())
                require(
                    (record["tag"], record["image"], record["case"])
                    == (tag, item["id"], name),
                    "Case key",
                )
                records.append(record)
                for reason in record["failures"]:
                    first.setdefault(f"first-{tag}-{reason}.npz", (record, item))
    require(len(list(pilot.glob("*.json"))) == len(records), "Extra cases")
    failures = verify_records(records, items)
    gate = json.loads((folder / "parity.json").read_text())
    require(gate["calls"] == 768 and gate["failures"] == failures, "Parity verdict")
    bound = json.loads((folder / "binding.json").read_text())
    keys = {
        (row["tag"], row["image"]): (
            row["output"],
            row["decisions"]["0.15"]["counts"][1],
        )
        for row in records
        if row["case"] == "all"
    }
    require(
        len(bound) == 128
        and keys
        == {(row["tag"], row["image"]): (row["output"], row["count"]) for row in bound},
        "Binding",
    )
    require(
        set(first) == {path.name for path in pilot.glob("*.npz")}, "Exception coverage"
    )
    examples = {}
    for name, (record, item) in first.items():
        with np.load(pilot / name) as data:
            require(json.loads(str(data["metadata"])) == record, "Exception metadata")
            require(hashed(data["image"]) == item["tensor"], "Exception image")
            require(
                hashed(data.get("ranked", data["exported"])) == record["output"],
                "Exception output",
            )
            replay = inspect_pair(
                (data["native"], data.get("native_ranked")),
                (data["exported"], data.get("ranked")),
            )
            for key in ("box", "score", "decisions", "cap_swaps"):
                require(json.loads(json.dumps(replay[key])) == record[key], key)
        examples[name] = dict(
            image=record["image"], case=record["case"], sha256=digest(pilot / name)
        )
    if failures:
        require(
            not any(
                (folder / name).exists()
                for name in ("quality", "timing.jsonl", "complete.json")
            ),
            "Gate bypass",
        )
    output = dict(failures=failures, bindings=len(bound), examples=examples)
    for tag in TAGS:
        rows = [row for row in records if row["tag"] == tag]
        output[tag] = summarize(rows)
        output[tag]["k80"] = summarize([row for row in rows if row["case"] == "all"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if diagnosis:
        publish_trace(diagnosis, records, output_dir)
    table(output_dir / "cases.csv", map(public_row, records))
    table(output_dir / "binding.csv", bound)
    write_json(
        output_dir / "placement.json",
        json.loads((folder / "placement.json").read_text()),
    )
    write_json(output_dir / "summary.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("manifest.json"))
    parser.add_argument("--diagnosis", type=Path)
    args = parser.parse_args()
    review(args.folder, args.manifest, args.output, args.diagnosis)
