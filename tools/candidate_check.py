"""Independent historical COCOeval runs and category budget cross-checks."""

import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from open_runtime import ranked_rows
from paired import table
from retention import rows
from val_score import evaluate, metrics, restored, suppress
from verify_candidates import OUT, SOURCE


def replay(item, arm, cut):
    with np.load(SOURCE / "dense" / (str(item["id"]) + ".npz")) as arrays:
        ranks = ranked_rows(arrays["ranked"][None], 80, cut)
        keys = arrays["pairs"][: len(ranks)]
        locations = arrays["positions"][keys // 80]
        ranks[:, 0] = locations * 80 + keys % 80
        if arm == "base":
            return ranks
        if arm == "delete_nms":
            seen = set()
            keep = []
            for j, loc in enumerate(locations):
                if loc not in seen:
                    keep.append(j)
                    seen.add(loc)
            return suppress(ranks[keep])[0]
        assert arm == "append"
        if len(ranks) < 300:
            return ranks
        original = set(ranks[:, 0].astype(int))
        dense = arrays["dense"]
        # Independent enumeration, sorted after excluding the production prefix.
        tail = []
        for c, p in zip(*np.nonzero(dense[4:] >= np.float32(cut))):
            key = 80 * p + c
            if key not in original:
                x, y, right, bottom = dense[:4, p]
                tail.append(
                    [
                        key,
                        c,
                        dense[4 + c, p],
                        (x + right) / 2,
                        (y + bottom) / 2,
                        right - x,
                        bottom - y,
                    ]
                )
        tail.sort(key=lambda r: (-r[2], r[0]))
        return np.vstack([ranks, np.array(tail, np.float32).reshape(-1, 7)])


def rematch(inputs):
    truth = COCO(str(inputs / "instances_val2017.json"))
    items = json.loads((inputs / "manifest.json").read_text())["images"]
    sample = rows("candidates/sample.csv")
    cats = sorted(truth.cats)
    expected = rows("attribution/effects.csv")
    ledger = []
    for group, arm, rule in (
        ("population", "base", "oof"),
        ("population", "delete_nms", "oof"),
        ("population", "base", "pooled"),
        ("population", "delete_nms", "pooled"),
        ("population", "append", "0.001"),
        ("target_gt", "append", "0.001"),
    ):
        positions = [int(r["position"]) for r in sample if int(r[group])]
        images = {items[p]["id"]: p for p in positions}
        cuts = {
            int(r["fold"]): float(r["cut"])
            for r in rows("attribution/cuts.csv")
            if r["rule"] == rule and r["arm"] == arm
        }
        predictions = []
        for p in positions:
            cut = cuts.get(p % 5, cuts.get(-1, 0.001))
            preds = restored(replay(items[p], arm, cut), items[p], cats)
            predictions.extend(preds)
        metric = evaluate(truth, list(images), cats, predictions)
        stats = metrics(metric)
        check = next(
            r
            for r in expected
            if (r["group"], r["arm"], r["rule"], r["cap"]) == (group, arm, rule, "100")
        )
        assert len(predictions) == int(check["alerts"])
        for k in ("ap", "ap50", "ap75"):
            assert abs(stats[k] - float(check[k])) < 0.000001
        actual = {}
        for rec in metric.evalImgs:
            if rec is None:
                continue
            p = images[rec["image_id"]]
            labels = np.where(rec["dtIgnore"], -1, rec["dtMatches"]).astype(int)
            for j, i in enumerate(rec["dtIds"]):
                actual[p, predictions[i - 1]["location"]] = labels[:, j]
        data = np.load("dense_" + arm + ".npy")
        fold = data[:, 0].astype(int) % 5
        levels = np.array([cuts.get(f, cuts.get(-1, 0.001)) for f in range(5)])
        keep = (
            np.isin(data[:, 0], positions)
            & (data[:, 3] < 100)
            & (data[:, 2] >= levels[fold])
        )
        assert keep.sum() == len(actual)
        compare = [actual[int(p), int(key)] for p, key in data[keep, :2]]
        np.testing.assert_array_equal(compare, data[keep, -10:])
        ledger.append(
            dict(
                group=group,
                arm=arm,
                rule=rule,
                images=len(images),
                rows=len(actual),
                **stats,
            )
        )
    table(OUT / "checks.csv", ledger)


def budgets():
    # Reconstruct the hindsight prefixes by locating the (cap+1)th false
    # score separately for each decoder and COCO class, dropping all ties.
    raw = np.load("audit.npz")["raw"]
    records = rows("candidates/transfer.csv")
    cats = np.array([int(r["category"]) for r in records])
    old = [
        r
        for r in rows("upgrade/hits.csv")
        if r["iou"] == "50" and int(r["v8_location"]) >= 0
    ]
    cuts = [
        float(r["cut"])
        for r in rows("candidates/cuts.csv")
        if r["arm"] == "geometry_nms" and r["rule"] == "oof"
    ]
    for name, prefix in (("returned", "raw"), ("geometry_nms", "both")):
        data = np.load(name + ".npy")
        p, r, w, y = data[:, :4].T
        score = raw[p, r, 4]
        cls = cats[raw[p, r, 5].astype(int)]
        valid = (w < 100) & (score >= np.float32(0.1))
        for record in records:
            c = int(record["category"])
            ids = {int(x["gt"]) for x in old if int(x["category"]) == c}
            locked = {
                int(x["gt"])
                for x in old
                if int(x["category"]) == c and int(x["class"]) >= 0
            }
            subset = valid & (cls == c)
            false = np.sort(score[subset & (y == 0)])[::-1]
            hit = subset & np.isin(y, list(ids))
            if prefix == "both":
                actual = set(y[hit & (score >= np.array(cuts)[p % 5])])
                assert len(actual - locked) == int(record["saved"])
                assert len(locked - actual) == int(record["lost"])
                assert len(actual) == int(record["both_hits"])
            assert len(locked) == int(record["class_hits"]) and len(ids) == int(
                record["old"]
            )
            for suffix, key in (
                ("at_class", "class_fp"),
                ("at_both", "both_fp"),
                ("shared", "raw_cost_shared"),
            ):
                cap = int(record[key])
                limit = false[cap] if cap < len(false) else -1
                assert np.sum(score[hit] > limit) == int(record[prefix + "_" + suffix])
                cost_key = prefix + "_cost_" + suffix.removeprefix("at_")
                assert np.sum(false > limit) == int(record[cost_key])


if __name__ == "__main__":
    with redirect_stdout(None):
        budgets()
        rematch(Path(sys.argv[1]))
