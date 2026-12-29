"""Private v1.17 CPU replay. Run from the staged manifest directory."""

import csv
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.mask import iou

from open_runtime import ranked_rows
from paired import ROOT, digest, require, table
from retention_inputs import endpoint_inputs
from val_score import evaluate, restored

REPORT = Path(__file__).resolve().parents[1]
OUT = REPORT / "results/upgrade"
PUBLIC = ROOT / "results/endpoints"


def bounds(events, old, budget):
    # Index by exact retained count. Keep entire tied groups, including FP.
    position, category, score, match = events.T
    retained = np.isin(match, old)
    groups = category.astype(int)
    for name, keys in (
        ("global", groups * 0),
        ("class", groups),
        ("class_fold", 5 * groups + position.astype(int) % 5),
    ):
        dp = np.array([0])
        for key in np.unique(keys):
            rows = np.flatnonzero(keys == key)
            rows = rows[np.argsort(-score[rows])]
            end = np.r_[np.diff(score[rows]) != 0, True]
            hits = np.cumsum(retained[rows])[end]
            costs = np.cumsum(match[rows] == 0)[end]
            choices, first = np.unique(hits, return_index=True)
            updated = np.full(len(dp) + hits[-1], 10**9)
            updated[: len(dp)] = dp
            for h, f in zip(choices, costs[first]):
                target = updated[h : h + len(dp)]
                np.minimum(target, dp + f, out=target)
            dp = updated
        yield dict(
            policy=name,
            old=len(old),
            budget=budget,
            common=np.flatnonzero(dp <= budget)[-1],
            fp90=dp[(9 * len(old) + 9) // 10 :].min(),
        )


def audit(run, cache):
    truth, images, high, low = endpoint_inputs(run)
    seals = json.loads((PUBLIC / "provenance.json").read_text())["sha256"]
    require(digest(run / "timing.jsonl") == seals["timing"], "Timing identity")
    quality = json.loads((run / "complete.json").read_text())["quality"]
    cats = sorted(truth.cats)
    index = {item["id"]: p for p, item in enumerate(images)}
    geometry = {}
    for cut in (0.15, 0.001):
        with (PUBLIC / f"geometry-{cut}.csv").open() as stream:
            geometry[cut] = list(csv.DictReader(stream))
        assert [int(r["image"]) for r in geometry[cut]] == list(index)
    raw = []
    events = []
    support = []
    missing = {}
    for level, offset in [(50, 0), (75, 5)]:
        for image, cat, gt in high[
            (high[:, 3 + offset] >= 0) & (low[:, 13 + offset] < 0), :3
        ]:
            missing.setdefault(image, []).append((level, cat, gt))
    for start in range(0, len(images), 100):
        block = images[start : start + 100]
        predictions = [[], []]
        for item in block:
            image = item["id"]
            path = run / "quality" / f"{image}.npz"
            require(digest(path) == quality[path.name], path)
            with np.load(path) as source:
                ranks = source["ranked"]
                raw.append(ranks[0])
                np.testing.assert_array_equal(ranked_rows(ranks, 80), source["yoloe26"])
                predictions[0].extend(restored(source["yoloe"], item, cats))
            rows = restored(ranked_rows(ranks, 80, 0), item, cats)
            for cut, records in geometry.items():
                valid = [r for r in rows if r["score"] >= np.float32(cut)]
                if cut == 0.001:
                    predictions[1].extend(valid)
                record = records[index[image]]
                counts = Counter(r["category_id"] for r in valid)
                assert len(valid) == int(record["ranked_valid"])
                assert sum(max(n - 100, 0) for n in counts.values()) == int(
                    record["yoloe26_trimmed"]
                )
            for level, cat, gt in missing.get(image, []):
                overlaps = iou([r["bbox"] for r in rows], [truth.anns[gt]["bbox"]], [0])
                eligible = np.flatnonzero(np.asarray(overlaps).ravel() >= level / 100)
                same = [j for j in eligible if rows[j]["category_id"] == cat]
                first = rows[same[0]] if same else None
                within = (
                    sum(r["category_id"] == cat for r in rows[: same[0]])
                    if same
                    else -1
                )
                status = "absent"
                if first:
                    status = "assigned"
                    if first["score"] < np.float32(0.001):
                        status = "below"
                    elif within >= 100:
                        status = "trimmed"
                support.append(
                    dict(
                        iou=level,
                        image=image,
                        category=cat,
                        gt=gt,
                        rank=first["location"] if first else -1,
                        class_rank=within,
                        status=status,
                        any_rank=rows[eligible[0]]["location"] if len(eligible) else -1,
                        filled=int(ranks[0, -1, 4] >= np.float32(0.001)),
                    )
                )
        for tag, selected in enumerate(predictions):
            metric = evaluate(truth, [item["id"] for item in block], cats, selected)
            for rec in metric.evalImgs:
                if rec is None:
                    continue
                labels = np.where(rec["dtIgnore"], -1, rec["dtMatches"]).astype(int)
                for j, ident in enumerate(rec["dtIds"]):
                    row = metric.cocoDt.anns[ident]
                    events.append(
                        (
                            tag,
                            index[row["image_id"]],
                            row["category_id"],
                            row["location"],
                            row["score"],
                            labels[0, j],
                            labels[5, j],
                        )
                    )
    events = np.array(events)
    for tag, ledger, cut in [(0, high, 0.15), (1, high, 0.15), (1, low, 0.001)]:
        subset = events[(events[:, 0] == tag) & (events[:, 4] >= np.float32(cut))]
        for col in (0, 1):
            matches = {
                (images[int(p)]["id"], c, gt): r
                for p, c, r, gt in subset[:, [1, 2, 3, 5 + col]]
                if gt > 0
            }
            expected = {
                (i, c, g): r
                for i, c, g, r in ledger[:, [0, 1, 2, 3 + 10 * tag + 5 * col]]
                if r >= 0
            }
            assert matches == expected
            print(
                tag,
                cut,
                col,
                len(matches),
                sum(subset[:, 5 + col] == 0),
                file=sys.stderr,
            )
    with (REPORT / "results/retention/support.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    assert [{k: str(row[k]) for k in expected[0]} for row in support] == expected
    table(OUT / "support.csv", support)
    old = events[events[:, 0] == 0, 5]
    table(
        OUT / "bounds.csv",
        bounds(events[events[:, 0] == 1][:, [1, 2, 4, 5]], old[old > 0], sum(old == 0)),
    )
    np.savez(cache, raw=raw, events=events)


if __name__ == "__main__":
    with redirect_stdout(None):
        audit(Path(sys.argv[1]), sys.argv[2])
