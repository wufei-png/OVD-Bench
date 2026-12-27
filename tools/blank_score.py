"""Score sealed D64 and R4936 active planes; retain sufficient statistics for paired replay."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
from pycocotools.coco import COCO

from blank_extend import D64, FROZEN, check_inputs, verify_graph
from blank_report import prediction, rows
from blank_rules import signed
from blank_run import ARMS, EDGES, ENDS, order, read
from empty_replay import FLOORS, IOU, ledger
from padding_study import CHANNEL_IDS
from paired import (
    LOCATIONS,
    ROOT,
    digest,
    hashed,
    replay,
    require,
    shards,
    table,
    winners,
    write_json,
)
from val_score import Pool, restored, suppress

EDGES_ALL = (*EDGES, ENDS)
COHORTS = ("D64", "R4936", "All")


def verify_collection(collection, pilot, items):
    seal = read(collection / "seal.json")
    require(
        seal["ids"] == [item["id"] for item in items[64:]]
        and seal["arms"] == list(ARMS),
        "Extension coverage",
    )
    for name in (
        "private.json",
        "bridge.csv",
        "independent-graph.json",
        "independent-placement.json",
    ):
        require(digest(collection / name) == seal["files"][name], name)
    identity = read(collection / "private.json")
    evidence = read(D64)
    require(
        identity["pilot"] == evidence["seal"]
        and identity["reference"] == evidence["reference"]
        and identity["text"] == evidence["text"]
        and identity["sources"] == {name: digest(ROOT / name) for name in FROZEN},
        "Extension identity",
    )
    verify_graph(collection, pilot)
    return dict(
        revision=identity["revision"],
        pilot=identity["pilot"],
        reference=identity["reference"],
        seal=digest(collection / "seal.json"),
        seconds=seal["seconds"],
        text=identity["text"],
    )


def load_planes(folder, item, index, hashes, checks):
    number = item["id"]
    path = folder / f"{number}.npy"
    require(digest(path) == hashes[path.name], path.name)
    planes = np.load(path)
    require(planes.shape == (4, 9, LOCATIONS) and planes.dtype == np.float32, number)
    outputs = dict(zip(ARMS, planes, strict=True))
    for arm, raw in outputs.items():
        row = checks.pop((number, arm))
        require(
            int(row["position"]) == order(index).index(arm) + 1
            and hashed(raw) == row["active"],
            f"Active planes {number}/{arm}",
        )
        if arm in ENDS:
            require(
                row["archive"] == row["active" if arm == "0000" else "full"],
                "Endpoint hash",
            )
    return outputs


def detections(raw, item):
    dense, labels = winners(raw, 5)
    result = {}
    for floor in FLOORS:
        kept, _ = suppress(replay(dense, labels, floor))
        result[floor] = restored(kept, item, CHANNEL_IDS)
    require(
        result[0.15]
        == [row for row in result[0.001] if row["score"] >= float(np.float32(0.15))],
        f"Detection prefix {item['id']}",
    )
    return result


def breakpoint_row(outputs, pools, key, column):
    number, category, target = key
    row = dict(image=number, category=category, annotation=target, iou=IOU[column])
    locations = {}
    channel = 4 + CHANNEL_IDS.index(category)
    for arm, raw in outputs.items():
        location = pools[arm, 0.001].ledger[key][column]
        locations[arm] = location
        score = -1
        if location >= 0:
            score = raw[channel, location]
            require(
                raw[4:, location].argmax() == channel - 4
                and score >= np.float32(0.001),
                "Matched class",
            )
        require(
            pools[arm, 0.15].ledger[key][column]
            == (location if score >= np.float32(0.15) else -1),
            f"GT prefix {key}/{arm}",
        )
        row["loc_" + arm] = location
        row["score_" + arm] = score
    for left, right in EDGES_ALL:
        location = locations[left]
        level = -1
        if location >= 0 and location == locations[right]:
            same = prediction(outputs[left][:, location], outputs[right][:, location])
            level = same["same_prediction"] + same["same_active"]
        row[f"exact_{left}_{right}"] = level
    original = locations["0000"]
    delta = (
        signed([raw[:, original] for raw in outputs.values()])
        if original >= 0
        else None
    )
    row["score_interaction"] = delta[channel] if delta is not None else None
    row["box_interaction"] = abs(delta[:4]).max() if delta is not None else None
    return row


def verify_endpoints(items, pools, run):
    for arm, name in zip(ENDS, ("mask", "empty"), strict=True):
        for floor in FLOORS:
            pool = pools[arm, floor]
            matches, errors = ledger(run, name, floor)
            expected = {
                (item["id"], *key): list(pair)
                for item in items
                for key, pair in matches[item["id"]].items()
            }
            require(pool.ledger == expected, f"Endpoint matches {arm}/{floor}")
            for item in items:
                number = item["id"]
                for category in CHANNEL_IDS:
                    require(
                        tuple(pool.false.get((number, category), (0, 0)))
                        == errors[number].get(category, (0, 0)),
                        f"Endpoint FP {arm}/{floor}/{number}/{category}",
                    )


def check_sample(pools, metrics):
    for row in rows(D64.parent / "objects.csv"):
        key = tuple(int(row[field]) for field in ("image", "category", "annotation"))
        for arm in ARMS:
            locations = pools[arm, float(row["floor"])].ledger[key]
            require(
                locations[IOU.index(float(row["iou"]))] == int(row["loc_" + arm]),
                "D64 GT",
            )
    for row in rows(D64.parent / "metrics.csv"):
        key = row["arm"], float(row["floor"])
        column = IOU.index(float(row["iou"]))
        require(
            sum(pair[column] for pair in pools[key].false.values()) == int(row["fp"]),
            "D64 FP",
        )
        require(
            all(
                abs(value - float(row[field])) < 1e-6
                for field, value in metrics[key].items()
            ),
            "D64 AP",
        )


def score_part(folder, items, offset, run, truth, tracks):
    hashes = read(folder / "seal.json")["files"]
    bridge = rows(folder / "bridge.csv")
    checks = {(int(row["image"]), row["arm"]): row for row in bridge}
    require(len(bridge) == len(checks) == len(items) * 4, "Bridge coverage")
    ids = [item["id"] for item in items]
    pools = {
        (arm, floor): Pool(truth, ids, sorted(CHANNEL_IDS))
        for arm in ARMS
        for floor in FLOORS
    }
    for start, batch in shards(items, 32):
        planes = {}
        predictions = defaultdict(list)
        for index, item in enumerate(batch, offset + start):
            outputs = load_planes(folder, item, index, hashes, checks)
            planes[item["id"]] = outputs
            for arm, raw in outputs.items():
                for floor, records in detections(raw, item).items():
                    predictions[arm, floor].extend(records)
        with redirect_stdout(None):
            for key, pool in pools.items():
                pool.add(list(planes), predictions[key])
        for number, outputs in planes.items():
            for ann in truth.imgToAnns[number]:
                key = (number, ann["category_id"], ann["id"])
                if key in pools["0000", 0.001].ledger:
                    for column in range(len(IOU)):
                        tracks.append(breakpoint_row(outputs, pools, key, column))
        if (start + len(batch)) % 512 == 0:
            print("Scored", start + len(batch), flush=True)
    require(not checks, "Extra bridge")
    verify_endpoints(items, pools, run)
    return pools


def join(first, rest):
    combined = {}
    for key, left in first.items():
        right = rest[key]
        require(left.seen.isdisjoint(right.seen), "Disjoint cohorts")
        pool = Pool(left.truth, left.ids + right.ids, left.categories)
        for part in (left, right):
            for field in ("seen", "records", "ledger", "false"):
                getattr(pool, field).update(getattr(part, field))
        pool.metric = right.metric
        combined[key] = pool
    return combined


def score(run, archive, pilot, collection, output):
    start = perf_counter()
    output.mkdir()
    items, _ = check_inputs(run, archive, pilot)
    evidence = verify_collection(collection, pilot, items)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    tracks = []
    first = score_part(pilot, items[:64], 0, run, truth, tracks)
    rest = score_part(collection, items[64:], 64, run, truth, tracks)
    require(len(tracks) == 15585 * 2, "Complete GT breakpoints")
    combined = join(first, rest)
    results = []
    for cohort, pools in zip(COHORTS, (first, rest, combined), strict=True):
        with redirect_stdout(None):
            metrics = {key: pool.finish() for key, pool in pools.items()}
        if cohort == "D64":
            check_sample(pools, metrics)
        for (arm, floor), pool in pools.items():
            results.append(
                dict(cohort=cohort, arm=arm, floor=floor, **metrics[arm, floor])
            )
            pool.save(output / f"{cohort}-{arm}-{floor}.npz", True)
    table(output / "metrics.csv", results)
    table(output / "breakpoints.csv", tracks)
    evidence["replay"] = digest(Path(__file__))
    evidence["files"] = {path.name: digest(path) for path in output.iterdir()}
    write_json(output / "score.json", evidence)
    print("Scored and sealed", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "archive", "pilot", "collection", "output"):
        parser.add_argument(name, type=Path)
    score(**vars(parser.parse_args()))
