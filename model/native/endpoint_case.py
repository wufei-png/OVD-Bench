"""Offline-only Top-300 counterexample from the sealed score trace."""

import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from check_generations import MANIFEST, ranked_keys, selection
from open_runtime import ranked_rows
from paired import digest, require, table
from val_score import evaluate, restored

TRACE = "87eeacabc64902cd2072df24905c183b7a5f2b49c8b055d102ef66e31b59fe4e"


def review(dense, ranked, truth, item):
    categories = sorted(truth.cats)
    target = truth.anns[166500]
    category = target["category_id"]
    label = categories.index(category)
    anchor = 32662
    scores = dense[4:]
    selected, ties = selection(dense, ranked)
    require((anchor, label) not in selected, "Expected censored pair")
    capped = ranked_rows(ranked, len(categories), 0.001)
    capped[:, 0] = [key[0] for key in ranked_keys(dense, ranked)[: len(capped)]]
    positions, labels = np.nonzero(scores.T >= np.float32(0.001))
    values = scores[labels, positions]
    left, right = dense[:2, positions].T, dense[2:4, positions].T
    full = np.column_stack(
        (positions, labels, values, (left + right) / 2, right - left)
    ).astype(np.float32)
    full = full[np.argsort(-values, kind="stable")]
    score = scores[label, anchor]
    best = scores.max(0)
    info = dict(
        image=item["id"],
        gt=target["id"],
        category=category,
        anchor=anchor,
        pairs=len(full),
        positions=len(set(positions)),
        score=score,
        anchor_rank=1 + np.sum(best > best[anchor]),
        global_rank=1 + np.sum(scores > score),
        category_rank=1 + np.sum(scores[label] > score),
        ties=np.sum(scores == score),
        boundary_ties=ties,
        returned_at_anchor=np.sum(capped[:, 0] == anchor),
    )
    for mode, rows in (("top300", capped), ("full", full)):
        predictions = restored(rows, item, categories)
        metric = evaluate(truth, [item["id"]], categories, predictions)
        records = [record for record in metric.evalImgs if record is not None]
        bus = next(record for record in records if record["category_id"] == category)
        column = bus["gtIds"].index(target["id"])
        require(not bus["gtIgnore"][column], "Ignored target")
        for index, threshold in enumerate(metric.params.iouThrs):
            matched = int(bus["gtMatches"][index, column])
            accepted = [
                record["dtMatches"][index, ~record["dtIgnore"][index]]
                for record in records
            ]
            tp = sum(np.count_nonzero(group) for group in accepted)
            used = sum(len(group) for group in accepted)
            kept = sum(len(record["dtIds"]) for record in records)
            yield dict(
                **info,
                mode=mode,
                iou=round(threshold, 2),
                valid=len(predictions),
                trimmed=len(predictions) - kept,
                ignored=kept - used,
                tp=tp,
                fp=used - tp,
                location=metric.cocoDt.anns[matched]["location"] if matched else -1,
                overlap=metric.ious[item["id"], category][
                    bus["dtIds"].index(matched), column
                ]
                if matched
                else None,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path("manifest.json").read_text())
    require(
        digest(args.archive) == TRACE
        and digest("manifest.json") == MANIFEST
        and manifest["annotations"] == digest("instances_val2017.json"),
        "Case integrity",
    )
    truth = COCO("instances_val2017.json")
    item = next(item for item in manifest["images"] if item["id"] == 211674)
    with np.load(args.archive) as source:
        table(
            args.output,
            (
                dict(source=name, **row)
                for name, ranks in (("native", "native_ranked"), ("exported", "ranked"))
                for row in review(source[name], source[ranks], truth, item)
            ),
        )
