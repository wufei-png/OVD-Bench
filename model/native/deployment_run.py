"""One sealed deployment holdout. The dense D64 collector remains independent."""

import argparse
import json
import os
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from check_generations import BOX_ATOL, MANIFEST, SCORE_ATOL, check, ranked_keys
from drift_review import assignments
from generation_run import (
    TAGS,
    bound_checks,
    collect,
    device,
    guard,
    open_pair,
    placement,
    verify_records,
)
from open_runtime import ranked_rows
from paired import digest, load_image, replay, require, winners, write_json
from path_b import Filter
from postprocess import nms


def decode(pair, cutoff, keys):
    dense, ranked = pair
    width = len(dense) - 4
    if ranked is None:
        candidates = replay(*winners(dense, width), cutoff)
        return candidates[:, :2].astype(int), nms(candidates)
    labels, anchors = np.nonzero(dense[4:] >= np.float32(cutoff))
    rows = ranked_rows(ranked, width, cutoff)
    for index, row in enumerate(rows):
        row[0] = keys[index][0]
    return np.column_stack((anchors, labels)), rows


def gt_delta(left, right):
    result = {}
    for index, name in enumerate(("50", "75")):
        before, after = left[0][index], right[0][index]
        require(before.keys() == after.keys(), "GT coverage")
        result[name] = dict(
            eligible=len(before),
            changed=[
                [int(key), before[key], after[key]]
                for key in before
                if before[key] != after[key]
            ],
            fp_lost=sorted(left[1][index] - right[1][index]),
            fp_gained=sorted(right[1][index] - left[1][index]),
        )
    return result


def audit(stats, before, after, item, name, *, truth=None):
    failures = [reason for reason in stats["failures"] if reason != "numeric"]
    stats["deployment"] = failures
    if stats["score"] > SCORE_ATOL:
        failures.append("score")
    delta = abs(before[0][:4] - after[0][:4])
    stats["offending"] = [
        [int(channel), int(anchor), float(delta[channel, anchor])]
        for channel, anchor in zip(*np.nonzero(delta > BOX_ATOL), strict=True)
    ]
    orders = []
    for dense, ranked in (before, after):
        if ranked is not None:
            require(np.all(dense[2:4] >= dense[:2]), "Invalid xyxy")
            orders.append(ranked_keys(dense, ranked))
        else:
            orders.append(None)
    stats["floors"] = {}
    for cutoff in (0.15, 0.001):
        candidates, finals = zip(
            *(
                decode(pair, cutoff, keys)
                for pair, keys in zip((before, after), orders, strict=True)
            ),
            strict=True,
        )
        left, right = (set(map(tuple, rows.tolist())) for rows in candidates)
        union = np.union1d(candidates[0][:, 0], candidates[1][:, 0])
        maximum = float(delta[:, union].max()) if len(union) else None
        if maximum is not None and maximum > BOX_ATOL:
            failures.append(f"union_{cutoff}")
        if left != right:
            failures.append(f"candidate_{cutoff}")
        first, second = (
            {(int(row[0]), int(row[1])): row[2:] for row in rows} for rows in finals
        )
        common = first.keys() & second.keys()
        change = np.array([abs(first[key] - second[key]) for key in common])
        final_box = float(change[:, 1:].max()) if common else None
        final_score = float(change[:, 0].max()) if common else None
        if (final_box or 0) > BOX_ATOL or (final_score or 0) > SCORE_ATOL:
            failures.append(f"final_{cutoff}")
        record = dict(
            union=len(union),
            maximum=maximum,
            lost=sorted(left - right),
            gained=sorted(right - left),
            final_box=final_box,
            final_score=final_score,
            reordered=[key for key in first if key in common]
            != [key for key in second if key in common],
        )
        stats["floors"][str(cutoff)] = record
        if name == "all":
            categories = sorted(truth.getCatIds())
            require(len(categories) == 80, "Category mapping")
            result = gt_delta(
                *(assignments(rows, item, truth, categories) for rows in finals)
            )
            record["gt"] = result
            for threshold, outcome in result.items():
                if outcome["changed"] or outcome["fp_lost"] or outcome["fp_gained"]:
                    failures.append(f"gt_{cutoff}_{threshold}")


def seal():
    guard()
    expected = os.environ["STUDY_SEAL"]
    require(digest("freeze.sha256") == expected, "Changed seal")
    subprocess.run(["sha256sum", "-c", "--quiet", "freeze.sha256"], check=True)
    guard()
    return expected


def verdict(records, items):
    require(len(items) == 64 and len({item["id"] for item in items}) == 64, "Holdout")
    dense = verify_records(records, items)
    for row in records:
        require(
            len(row.get("inverse", [])) == (2 if row["case"] == "reverse" else 0),
            "Inverse",
        )
        for stats in [row, *row.get("inverse", [])]:
            require(set(stats["floors"]) == {"0.15", "0.001"}, "Missing floor")
            for floor in stats["floors"].values():
                if row["case"] == "all":
                    require(set(floor["gt"]) == {"50", "75"}, "Missing GT")
    failures = Counter(reason for row in records for reason in set(row["deployment"]))
    return dict(dense=dense, deployment=failures, calls=len(records))


def run(folder):
    import torch
    from compare import gpu
    from pycocotools.coco import COCO

    identity = device()
    frozen = seal()
    require(digest("manifest.json") == MANIFEST, "Manifest")
    manifest = json.loads(Path("manifest.json").read_text())
    images = manifest["images"]
    require(
        len(images) == len({item["id"] for item in images}) == 5000
        and digest("instances_val2017.json") == manifest["annotations"],
        "Inputs",
    )
    items = images[64:128]
    folder.mkdir()
    pilot = folder / "pilot"
    pilot.mkdir()
    torch.set_num_threads(4)
    texts = {tag: np.load(tag + "-80.npy") for tag in TAGS}
    host = load_image(items[0])
    profiles = {
        tag: placement(tag + ".onnx", dict(images=host, text=texts[tag.split("-")[0]]))
        for tag in (*TAGS, "yoloe26-probe")
    }
    write_json(folder / "placement.json", profiles)
    inspect = partial(audit, truth=COCO("instances_val2017.json"))
    records = []
    with torch.inference_mode():
        for tag in reversed(TAGS):
            records.extend(check(tag, items, True, pilot, audit=inspect))
    status = verdict(records, items)
    nets = open_pair(gpu(host), texts)
    with Filter(80) as workspace:
        bound_checks(folder, items, nets, workspace, records)
        require(device() == identity and seal() == frozen, "Environment changed")
        write_json(folder / "holdout.json", dict(**status, seal=frozen, bound=128))
        require(not status["deployment"], f"Deployment rejected: {status}")
        collect(folder, images, nets, workspace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
