"""Post hoc F=0 decoder audit. Print compact counts from the private archives."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from boundary_verify import check
from boundary_voc import match
from expansion import FLOOR, IOUS, evaluate
from expansion_collect import inputs
from expansion_screen import WORDS, load_inputs, word_item
from paired import digest, hashed, require
from postprocess import nms
from val_score import restored, suppress


def records(root, screen):
    run = "screen01" if screen else "person01"
    evidence = json.loads(
        (Path("results/expansion") / run / "evidence.json").read_text()
    )
    path = root / run / "forecast.jsonl"
    require(
        digest(path) == evidence["forecast" if screen else "forecast.jsonl"], "seal"
    )
    items = (
        load_inputs(root / "screen-inputs")[0]
        if screen
        else inputs(root / "stage", False)
    )
    with path.open() as stream:
        for image in items:
            for j, word in enumerate(WORDS if screen else ["person"]):
                data = json.loads(next(stream))
                name = image["id"]
                require(
                    data["image"] == name and data.get("word", "person") == word,
                    "order",
                )
                a = np.load(root / run / f"{word if screen else 0}-{name}.npy")
                require(
                    hashed(a) == data["planes"] and hashed(a[:10]) == data["control"],
                    "dense",
                )
                item = word_item(image, j) if screen else image
                cells = evaluate(a, item, 0)["cells"]
                require(cells == data["cells"], "decoder")
                yield word, item, a, cells["00"], cells["01"]
        require(not stream.read(), "trailing records")


def grouped(a, item, base, gated):
    # Append label 7 only, or all its above-floor candidates. Never take
    # a second old label. Composite keys allow two rows at one location.
    old = a[4:10].argmax(0)
    best = a[4:10].max(0)
    i = np.flatnonzero(best >= FLOOR)
    j = np.flatnonzero((a[10] >= FLOOR) & ((a[10] > best) if gated else True))
    loc = np.r_[i, j]
    rows = np.column_stack(
        (loc, np.r_[old[i], np.full(len(j), 6)], np.r_[best[i], a[10, j]], a[:4, loc].T)
    ).astype(np.float32)
    kept, _ = suppress(rows)
    require(kept.tobytes() == nms(rows).tobytes(), "nms")
    if not gated:
        # Independent one-label COCOeval cross-check with original locations.
        gt = [dict(g, category=1) for g in item["gt"] if g["category"] == 7]
        check(a[[0, 1, 2, 3, 10]], np.arange(a.shape[1]), dict(item, gt=gt))
    predictions = restored(kept, item, range(1, 8))
    for new, cell in enumerate(base):
        require(
            [r.tobytes().hex() for r in kept if (r[1] == 6) == new]
            == [
                s
                for s in cell["kept"]
                if (np.frombuffer(bytes.fromhex(s), np.float32)[1] == 6) == new
            ],
            "ordered bytes",
        )
        require(split(predictions, new) == split(cell["restored"], new), "restoration")
        for key, threshold in IOUS.items():
            targets = [g for g in item["gt"] if (g["category"] == 7) == new]
            hits, fp = match(split(predictions, new), targets, threshold)
            require(
                cell[("old", "new")[new]][key]
                == dict(hits={str(g): i for g, i in hits.items()}, fp=fp),
                "assignment",
            )
    return predictions


def split(rows, new):
    return [r for r in rows if (r["category_id"] == 7) == new]


def overlap(a, b):
    x, y, w, h = a["bbox"]
    u, v, s, t = b["bbox"]
    inter = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    return inter / (w * h + s * t - inter)


def outcomes(rows, item, key):
    hits, fp = match(rows, item["gt"], IOUS[key])
    hit = set(hits.values()) - {-1}
    labels = {}
    for i, r in enumerate(rows):
        loc = r["location"]
        require(
            loc not in labels
            and sum(t["category_id"] == r["category_id"] for t in rows[:i]) < 100,
            "key/cap",
        )
        if loc in hit:
            labels[loc] = "T"
        else:
            labels[loc] = (
                "F"
                if match(rows[: i + 1], item["gt"], IOUS[key])[1]
                > match(rows[:i], item["gt"], IOUS[key])[1]
                else "I"
            )
    require(list(labels.values()).count("F") == fp, "fp")
    return {g: loc for g, loc in hits.items() if loc >= 0}, fp, labels


def audit(stats, item, key, control, rows):
    sides = [split(rows, n) for n in range(2)]
    labels = []
    for n, side in enumerate(sides):
        group = ["old", "new"][n]
        hits, fp, status = outcomes(side, item, key)
        labels.append(status)
        ref = control[group][key]
        before = {int(g): loc for g, loc in ref["hits"].items() if loc >= 0}
        stats[group + "_tp"] += len(hits)
        stats[group + "_fp"] += fp
        stats[group + "_switch"] += sum(
            hits[g] != before[g] for g in hits.keys() & before.keys()
        )
        for direction, x, y in [("gain", hits, before), ("loss", before, hits)]:
            stats.setdefault(group + "_" + direction, []).extend(
                [item["id"], g, x[g]] for g in sorted(x.keys() - y.keys())
            )
    for left in sides[0]:
        for right in sides[1]:
            i, j = left["location"], right["location"]
            for group, test in [
                ("same", i == j),
                ("iou50", overlap(left, right) >= 0.5),
                ("iou75", overlap(left, right) >= 0.75),
            ]:
                if test:
                    if i == j:
                        require(left["bbox"] == right["bbox"], "shared box")
                    if labels[0][i] + labels[1][j] == "TT" and group == "iou50":
                        stats.setdefault("both_hits", []).append(
                            [item["id"], i, j, overlap(left, right)]
                        )
                    stats.setdefault(group, Counter())[labels[0][i] + labels[1][j]] += 1


def trace(item, a, base, control, arms):
    # Only the two observed changes of interest. No private boxes exported.
    gt = next(g for g in item["gt"] if g["id"] == 1)
    x, y, r, b = gt["box"]
    target = {"bbox": [x, y, r - x, b - y]}
    bus = item["id"] == "005737"
    locs = [32551, 32550] if bus else [32703]
    if bus:
        require(
            base["parent"]["32550"] == 32551 and "32550" not in control["parent"],
            "release",
        )
    return dict(
        scores={str(i): [float(a[9 if bus else 4, i]), float(a[10, i])] for i in locs},
        parent01=control["parent"].get(str(locs[0])),
        rows={
            name: [
                [p["location"], p["category_id"], overlap(p, target)]
                for p in rows
                if p["location"] in locs
            ]
            for name, rows in arms.items()
        },
    )


def main(root):
    result = {}
    for screen in [False, True]:
        for word, item, a, base, control in records(root, screen):
            arms = {
                "01": control["restored"],
                "join": grouped(a, item, [base, control], True),
                "free": grouped(a, item, [base], False),
            }
            if (word, item["id"]) in [("train", "005737"), ("sheep", "008343")]:
                result[word + "/" + item["id"]] = trace(item, a, base, control, arms)
            for key in IOUS:
                for name, rows in arms.items():
                    stats = result.setdefault(f"{word}/{key}/{name}", Counter())
                    stats["images"] += 1
                    audit(stats, item, key, control, rows)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
