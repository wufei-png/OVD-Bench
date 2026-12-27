"""Offline paired quality from the sealed endpoint archives."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from check_generations import MANIFEST
from generation_run import TAGS
from open_runtime import ranked_rows
from paired import digest, replay, require, table, write_json
from postprocess import nms


def matches(left, right):
    if not left or not right:
        return
    first, second = (
        np.asarray([row["bbox"] for row in rows]) for rows in (left, right)
    )
    labels, classes = (
        np.array([row["category_id"] for row in rows]) for rows in (left, right)
    )
    source, target = np.nonzero(labels[:, None] == classes)
    start, end = first[source], second[target]
    size = np.minimum(
        start[:, :2] + start[:, 2:], end[:, :2] + end[:, 2:]
    ) - np.maximum(start[:, :2], end[:, :2])
    area = np.maximum(size, 0).prod(axis=1)
    overlap = area / (start[:, 2:].prod(axis=1) + end[:, 2:].prod(axis=1) - area)
    used, matched = set(), set()
    for index in np.argsort(-overlap, kind="stable"):
        if overlap[index] < 0.5:
            break
        if source[index] not in used and target[index] not in matched:
            used.add(source[index])
            matched.add(target[index])
            yield source[index], target[index], overlap[index]


def geometry(left, right):
    values = list(matches(left, right))
    return len(values), sum(overlap >= 0.75 for _, _, overlap in values)


def multiplicity(rows):
    labels = defaultdict(set)
    for row in rows:
        labels[tuple(row[:4])].add(row[5])
    return dict(
        unique_boxes=len(labels),
        multi_boxes=sum(len(group) > 1 for group in labels.values()),
        extra_classes=sum(len(group) - 1 for group in labels.values()),
    )


def trims(results):
    counts = Counter(row["category_id"] for row in results)
    return {category: count - 100 for category, count in counts.items() if count > 100}


def score(folder, items, truth, seal, cutoff):
    from val_score import Pool, restored

    categories = sorted(truth.getCatIds())
    pools = [
        Pool(truth, [item["id"] for item in items], categories, range(10))
        for tag in TAGS
    ]
    rows, exclusions = [], []
    differences = {50: [], 75: []}
    for start in range(0, len(items), 100):
        block = items[start : start + 100]
        predictions = [[], []]
        for item in block:
            path = folder / "quality" / f"{item['id']}.npz"
            require(digest(path) == seal[path.name], "Quality digest")
            with np.load(path) as source:
                direct = replay(source["dense"], source["labels"], cutoff)
                ranked = source["ranked"]
                finals = nms(direct), ranked_rows(ranked, 80, cutoff)
                if cutoff == 0.15:
                    for tag, final in zip(TAGS, finals, strict=True):
                        np.testing.assert_array_equal(final, source[tag])
            pair = [restored(final, item, categories) for final in finals]
            for collection, results in zip(predictions, pair, strict=True):
                collection.extend(results)
            stats = {}
            for tag, results in zip(TAGS, pair, strict=True):
                removed = trims(results)
                stats[tag + "_trimmed"] = sum(removed.values())
                for category, count in removed.items():
                    exclusions.append(
                        dict(
                            image=item["id"], tag=tag, category=category, trimmed=count
                        )
                    )
            paired = list(matches(*pair))
            for threshold, values in differences.items():
                changes = [
                    pair[1][target]["score"] - pair[0][source]["score"]
                    for source, target, overlap in paired
                    if overlap >= threshold / 100
                ]
                values.extend(changes)
                stats[f"match{threshold}"] = len(changes)
                stats[f"sum_delta{threshold}"] = sum(changes)
            rows.append(
                dict(
                    image=item["id"],
                    v8_candidates=len(direct),
                    v8_final=len(finals[0]),
                    ranked_final=len(finals[1]),
                    cap=int(len(finals[1]) == 300),
                    v8_valid=len(pair[0]),
                    ranked_valid=len(pair[1]),
                    **multiplicity(ranked[0, : len(finals[1])]),
                    **stats,
                )
            )
        for pool, results in zip(pools, predictions, strict=True):
            pool.add([item["id"] for item in block], results)
    table(folder / f"geometry-{cutoff}.csv", rows)
    if exclusions:
        table(folder / f"trim-{cutoff}.csv", exclusions)
    result = {tag: pool.finish() for tag, pool in zip(TAGS, pools, strict=True)}
    result["counts"] = {
        key: sum(row[key] for row in rows) for key in rows[0] if key != "image"
    }
    result["delta_pp"] = {
        key: result[TAGS[1]][key] - value for key, value in result[TAGS[0]].items()
    }
    for threshold, values in differences.items():
        result[str(threshold)] = dict(
            unmatched=[
                result["counts"][key] - len(values)
                for key in ("v8_valid", "ranked_valid")
            ],
            mean=float(np.mean(values)),
            mean_abs=float(np.mean(np.abs(values))),
            p05_p50_p95=np.percentile(values, [5, 50, 95]).tolist(),
        )
    for tag, pool in zip(TAGS, pools, strict=True):
        kept = sum(len(record["dtScores"]) for record in pool.records.values())
        valid = result["counts"]["v8_valid" if tag == TAGS[0] else "ranked_valid"]
        require(
            kept == valid - result["counts"][tag + "_trimmed"], "maxDets accounting"
        )
        pool.save(folder / f"{tag}-{cutoff}.npz", cutoff == 0.15)
    return result


if __name__ == "__main__":
    from pycocotools.coco import COCO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    manifest = json.loads(Path("manifest.json").read_text())
    require(
        digest("manifest.json") == MANIFEST
        and manifest["annotations"] == digest("instances_val2017.json"),
        "Inputs",
    )
    truth = COCO("instances_val2017.json")
    if (folder / "endpoint.json").exists():
        require(
            json.loads((folder / "endpoint.json").read_text())["complete"]
            == digest(folder / "complete.json"),
            "Endpoint seal",
        )
    seal = json.loads((folder / "complete.json").read_text())["quality"]
    require(len(seal) == 5000, "Quality coverage")
    for cutoff in (0.15, 0.001):
        write_json(
            folder / f"score-{cutoff}.json",
            score(folder, manifest["images"], truth, seal, cutoff),
        )
