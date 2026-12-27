"""Offline paired quality from the sealed endpoint archives."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_generations import MANIFEST
from generation_run import TAGS
from open_runtime import ranked_rows
from paired import digest, replay, require, table, write_json
from postprocess import nms


def geometry(left, right):
    if not left or not right:
        return 0, 0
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
    high = 0
    for index in np.argsort(-overlap, kind="stable"):
        if overlap[index] < 0.5:
            break
        if source[index] not in used and target[index] not in matched:
            used.add(source[index])
            matched.add(target[index])
            high += int(overlap[index] >= 0.75)
    return len(used), high


def score(folder, items, truth, seal, cutoff):
    from val_score import Pool, restored

    categories = sorted(truth.getCatIds())
    pools = [Pool(truth, [item["id"] for item in items], categories) for tag in TAGS]
    rows = []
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
            low, high = geometry(*pair)
            rows.append(
                dict(
                    image=item["id"],
                    v8_candidates=len(direct),
                    v8_final=len(finals[0]),
                    ranked_final=len(finals[1]),
                    cap=int(len(finals[1]) == 300),
                    v8_valid=len(pair[0]),
                    ranked_valid=len(pair[1]),
                    match50=low,
                    match75=high,
                )
            )
        for pool, results in zip(pools, predictions, strict=True):
            pool.add([item["id"] for item in block], results)
    table(folder / f"geometry-{cutoff}.csv", rows)
    result = {tag: pool.finish() for tag, pool in zip(TAGS, pools, strict=True)}
    result["counts"] = {
        key: sum(row[key] for row in rows) for key in rows[0] if key != "image"
    }
    reference, other = pools
    require(reference.ledger.keys() == other.ledger.keys(), "GT coverage")
    for index, threshold in enumerate(("50", "75")):
        pairs = [
            (values[index] >= 0, other.ledger[key][index] >= 0)
            for key, values in reference.ledger.items()
        ]
        result[threshold] = dict(
            gt=len(pairs),
            lost=sum(first and not second for first, second in pairs),
            gained=sum(second and not first for first, second in pairs),
            tp=[sum(column) for column in zip(*pairs, strict=True)],
            fp=[sum(values[index] for values in pool.false.values()) for pool in pools],
        )
    for tag, pool in zip(TAGS, pools, strict=True):
        pool.save(folder / f"{tag}-{cutoff}.npz", False)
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
    seal = json.loads((folder / "complete.json").read_text())["quality"]
    require(len(seal) == 5000, "Quality coverage")
    for cutoff in (0.15, 0.001):
        write_json(
            folder / f"score-{cutoff}.json",
            score(folder, manifest["images"], truth, seal, cutoff),
        )
