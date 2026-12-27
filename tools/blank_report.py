"""Verify and replay the sealed D64 four-mask collection without inference."""

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from blank_run import ARMS, EDGES, ENDS, PUBLIC, order, read, reference
from empty_replay import (
    EMPTY,
    FLOORS,
    IOU,
    MASK,
    SWAPS,
    decode,
    evaluate_image,
    inverse,
    ledger,
)
from padding_study import CHANNEL_IDS, compare_active
from paired import (
    ROOT,
    LOCATIONS,
    digest,
    hashed,
    replay,
    require,
    table,
    winners,
    write_json,
)
from postprocess import nms
from val_score import Pool, restored, suppress
from val_trace import overlap, padded

FIELDS = ("cx", "cy", "width", "height", *(f"score_{number}" for number in CHANNEL_IDS))


def rows(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def interaction(values):
    return values["1111"] - values["1000"] - values["0111"] + values["0000"]


def outcome(locations):
    hits = {key: int(location >= 0) for key, location in locations.items()}
    loss = hits["0000"] > hits["1111"]
    return dict(
        **{"loc_" + key: value for key, value in locations.items()},
        **{"hit_" + key: value for key, value in hits.items()},
        interaction=interaction(hits),
        cell=f"{hits['1000']}{hits['0111']}" if loss else None,
        sufficient=1 - hits["1000"] if loss else None,
        rescued=hits["0111"] if loss else None,
    )


def prediction(before, after):
    require(before.shape == after.shape == (9,), "Location vector")
    original, current = before[4:].argmax(), after[4:].argmax()
    same_box = before[:4].tobytes() == after[:4].tobytes()
    same_label = original == current
    same_score = before[4 + original].tobytes() == after[4 + current].tobytes()
    return dict(
        same_box=int(same_box),
        same_label=int(same_label),
        same_score=int(same_score),
        same_prediction=int(same_box and same_label and same_score),
        same_active=int(before.tobytes() == after.tobytes()),
    )


def details(context, item, target, location, column):
    raw, direct, evaluated = context
    candidates, parents, _ = direct
    _, _, assigned, detections = evaluated
    values = raw[:, location]
    channel = int(values[4:].argmax())
    label = CHANNEL_IDS[channel]
    score = values[4 + channel]
    single = np.array([[location, channel, score, *values[:4]]], np.float32)
    converted = restored(single, item, CHANNEL_IDS)
    result = dict(
        **dict(zip(FIELDS, values, strict=True)),
        winner=label,
        score=score,
        target_score=values[4 + CHANNEL_IDS.index(target["category_id"])],
        gt_iou=overlap(converted[0]["bbox"], target["bbox"]) if converted else None,
        rank=None,
        class_rank=None,
        parent=None,
        parent_iou=None,
        parent_score=None,
        kept_rank=None,
        eval_rank=None,
        assigned=None,
        matched=0,
    )
    index = np.searchsorted(candidates[:, 0], location)
    if index == len(candidates) or int(candidates[index, 0]) != location:
        return result
    ahead = candidates[:, 2] > score
    ahead[:index] |= candidates[:index, 2] == score
    result.update(
        rank=int(ahead.sum() + 1),
        class_rank=int((ahead & (candidates[:, 1] == channel)).sum() + 1),
    )
    parent = parents[index]
    if parent >= 0:
        result.update(
            parent=int(candidates[parent, 0]),
            parent_score=candidates[parent, 2],
            parent_iou=overlap(padded(values[:4]), padded(candidates[parent, 3:])),
        )
    else:
        result["kept_rank"] = int(
            np.flatnonzero(direct[2][:, 0] == location).item() + 1
        )
        if converted:
            ordered = [
                entry["location"]
                for entry in detections
                if entry["category_id"] == label
            ]
            result["eval_rank"] = ordered.index(location) + 1
            if result["eval_rank"] <= 100:
                result["assigned"] = assigned[location][column]
                result["matched"] = int(result["assigned"] == target["id"])
    return result


def trace_object(item, target, column, floor, contexts, original, replacement, output):
    key = dict(
        image=item["id"],
        category=target["category_id"],
        annotation=target["id"],
        iou=IOU[column],
        floor=floor,
    )
    locations = {
        arm: context[2][0][key["category"], key["annotation"]][column]
        for arm, context in contexts.items()
    }
    output["objects"].append(dict(**key, **outcome(locations)))
    anchors = sorted({original, replacement, *locations.values()} - {-1})
    for location in anchors:
        values = {
            arm: context[0][:, location].astype(np.float64)
            for arm, context in contexts.items()
        }
        output["contrasts"].append(
            dict(
                **key,
                location=location,
                **dict(zip(FIELDS, interaction(values), strict=True)),
            )
        )
    for arm, context in contexts.items():
        records = {}
        for location in anchors:
            record = details(context, item, target, location, column)
            require(record["matched"] == (location == locations[arm]), "Assignment")
            records[location] = record
            output["candidates"].append(
                dict(
                    **key,
                    arm=arm,
                    location=location,
                    **record,
                    **prediction(
                        contexts["0000"][0][:, location], context[0][:, location]
                    ),
                )
            )
        if original < 0 or replacement < 0 or original == replacement:
            continue
        old, new = records[original], records[replacement]
        output["pairs"].append(
            dict(
                **key,
                arm=arm,
                original=original,
                replacement=replacement,
                matched=locations[arm],
                gap=float(new["score"]) - float(old["score"]),
                target_gap=float(new["target_score"]) - float(old["target_score"]),
                mutual_iou=overlap(
                    padded(context[0][:4, original]),
                    padded(context[0][:4, replacement]),
                ),
                same_class=int(old["winner"] == new["winner"]),
                original_rank=old["rank"],
                replacement_rank=new["rank"],
                original_parent=old["parent"],
                replacement_parent=new["parent"],
                takeover=int(
                    old["parent"] == replacement and locations[arm] == replacement
                ),
                reverse=int(new["parent"] == original and locations[arm] == original),
            )
        )


def swaps(item, truth, floor, contexts, output):
    for left, right in EDGES:
        before, after = (contexts[arm][2][0] for arm in (left, right))
        changes = []
        for key, pair in before.items():
            for column, location in enumerate(pair):
                sign = int(after[key][column] >= 0) - int(location >= 0)
                if sign:
                    changes.append(
                        dict(
                            image=item["id"],
                            category=key[0],
                            annotation=key[1],
                            floor=floor,
                            iou=IOU[column],
                            left=left,
                            right=right,
                            sign=sign,
                        )
                    )
        if not changes:
            continue
        views = [winners(contexts[arm][0], 5) for arm in (left, right)]
        for bits in (MASK, EMPTY, *SWAPS, *(inverse(code) for code in SWAPS)):
            kept = decode(views, floor, bits)[2]
            matches = evaluate_image(truth, item, kept)[0]
            if bits in (MASK, EMPTY):
                require(matches == (before if bits == MASK else after), "Swap endpoint")
            for row in changes:
                row["loc_" + bits] = matches[row["category"], row["annotation"]][
                    IOU.index(row["iou"])
                ]
        output["swaps"].extend(changes)


def verify_planes(path, checks, index, item, archived, names):
    planes = np.load(path)
    require(
        planes.shape == (4, 9, LOCATIONS) and planes.dtype == np.float32, "D64 shape"
    )
    outputs = dict(zip(ARMS, planes, strict=True))
    for arm, raw in outputs.items():
        check = checks[item["id"], arm]
        require(int(check["position"]) == order(index).index(arm) + 1, "Schedule")
        require(
            hashed(raw) == check["active"] and check["probe"] == check["full"],
            "Probe parity",
        )
        if arm in ENDS:
            name = "mask" if arm == "0000" else "empty"
            pos = names.index(name)
            require(
                check["shared"] == check["full"]
                and check["active"] == archived["active"][pos],
                "Endpoint",
            )
            require(
                check["archive"]
                == (archived["active"][pos] if arm == "0000" else archived["raw"][pos]),
                "Archive",
            )
            if arm == "1111":
                require(check["full"] == check["archive"], "Full Empty")
    return outputs


def analyze_image(item, truth, outputs, archived, names, books, pools, output):
    number = item["id"]
    for left, right in (*EDGES, ENDS):
        output["comparisons"].append(
            dict(
                image=number,
                left=left,
                right=right,
                **compare_active(outputs[left], outputs[right]),
            )
        )
    contexts = {}
    for floor in FLOORS:
        current = {}
        for arm, raw in outputs.items():
            view = winners(raw, 5)
            direct = decode((view, view), floor, MASK)
            candidates, parents, kept = direct
            require(np.array_equal(nms(candidates), kept), "NumPy NMS")
            evaluated = evaluate_image(truth, item, kept)
            restored_rows = restored(kept, item, CHANNEL_IDS)
            if arm in ENDS:
                pos = names.index("mask" if arm == "0000" else "empty")
                expected = replay(
                    archived["dense"][pos], archived["labels"][pos], floor
                )
                selected, suppressed = suppress(expected)
                require(
                    np.array_equal(candidates, expected)
                    and np.array_equal(parents, suppressed)
                    and np.array_equal(kept, selected)
                    and restored_rows == restored(selected, item, CHANNEL_IDS),
                    "Decoder bridge",
                )
                require(
                    evaluated[:2] == tuple(book[number] for book in books[arm, floor]),
                    "GT/FP bridge",
                )
            pools[arm, floor].add([number], restored_rows)
            current[arm] = (raw, direct, evaluated)
        contexts[floor] = current
        swaps(item, truth, floor, current, output)
    for key, high in contexts[0.15]["0000"][2][0].items():
        for column, original in enumerate(high):
            replacement = contexts[0.001]["1111"][2][0][key][column]
            for floor, current in contexts.items():
                trace_object(
                    item,
                    truth.anns[key[1]],
                    column,
                    floor,
                    current,
                    original,
                    replacement,
                    output,
                )


def validate(output):
    selected = [row for row in output["objects"] if row["iou"] == 0.5]
    high = {
        row["annotation"] for row in selected if row["floor"] == 0.15 and row["cell"]
    }
    low = {
        row["annotation"] for row in selected if row["floor"] == 0.001 and row["cell"]
    }
    require(
        (len(high), len(high - low), len(low - high)) == (40, 39, 13), "Primary cohorts"
    )
    pairs = [
        row
        for row in output["pairs"]
        if row["iou"] == 0.5
        and row["annotation"] in high
        and row["arm"] == "1111"
        and row["floor"] == 0.001
    ]
    require(
        len(pairs) == 35 and sum(row["takeover"] for row in pairs) == 34,
        "Historical replacements",
    )
    return {
        f"{iou}/{floor}": dict(
            Counter(
                row["cell"]
                for row in output["objects"]
                if row["cell"] and row["iou"] == iou and row["floor"] == floor
            )
        )
        for iou in IOU
        for floor in FLOORS
    }


def report(run, archive, collection, destination):
    require(
        not any(
            destination.resolve().is_relative_to(folder.resolve())
            for folder in (run, archive, collection)
        ),
        "Private tree",
    )
    sample, reference_seal = reference(run, archive)
    seal = read(collection / "seal.json")
    ids = [item["id"] for item in sample]
    require(seal["ids"] == ids and seal["arms"] == list(ARMS), "Coverage")
    for name, sha in seal["files"].items():
        require(digest(collection / name) == sha, name)
    private = read(collection / "private.json")
    for name, sha in private["sources"].items():
        require(digest(ROOT / name) == sha, name)
    for name in ("shared", "independent", "probe"):
        graph = read(PUBLIC / "evidence.json")[name]
        require(
            digest(collection / f"{name}-placement.json") == graph["placement"]
            and read(collection / f"{name}-graph.json")["sha256"] == graph["sha256"],
            name,
        )
    bridge = rows(collection / "bridge.csv")
    checks = {(int(row["image"]), row["arm"]): row for row in bridge}
    require(len(bridge) == len(checks) == 256, "Bridge rows")
    truth = COCO("instances_val2017.json")
    output = defaultdict(list)
    books = {
        (arm, floor): ledger(run, name, floor)
        for arm, name in zip(ENDS, ("mask", "empty"), strict=True)
        for floor in FLOORS
    }
    pools = {
        (arm, floor): Pool(truth, ids, sorted(CHANNEL_IDS))
        for arm in ARMS
        for floor in FLOORS
    }
    for index, item in enumerate(sample):
        number = item["id"]
        with np.load(run / "B" / f"{number}.npz") as archived:
            names = reference_seal["names"]
            require(
                archived["id"].item() == number and archived["names"].tolist() == names,
                number,
            )
            outputs = verify_planes(
                collection / f"{number}.npy", checks, index, item, archived, names
            )
            analyze_image(item, truth, outputs, archived, names, books, pools, output)
    for (arm, floor), pool in pools.items():
        metrics = pool.finish()
        for column, iou in enumerate(IOU):
            output["metrics"].append(
                dict(
                    arm=arm,
                    floor=floor,
                    iou=iou,
                    eligible=len(pool.ledger),
                    hits=sum(pair[column] >= 0 for pair in pool.ledger.values()),
                    fp=sum(pair[column] for pair in pool.false.values()),
                    **metrics,
                )
            )
    cells = validate(output)
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in output.items():
        table(destination / f"{name}.csv", records)
    for name in ("bridge.csv", "effects.csv"):
        shutil.copyfile(collection / name, destination / name)
    write_json(
        destination / "evidence.json",
        dict(
            revision=private["revision"],
            reference=private["reference"],
            text=private["text"],
            seconds=seal["seconds"],
            seal=digest(collection / "seal.json"),
            cells=cells,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "archive", "collection", "destination"):
        parser.add_argument(name, type=Path)
    with redirect_stdout(None):
        report(**vars(parser.parse_args()))
