"""Rematch counterfactuals on the frozen one-to-one head outputs."""

import json
import sys
from contextlib import redirect_stdout
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import iou

from check_generations import MANIFEST
from paired import digest, table
from postprocess import corners
from retention import rows
from val_score import suppress
from verify_candidates import OUT, SOURCE

# Parent for the decoder contrast. The evaluator cap is a separate intervention.
PARENT = dict(
    base="base",
    stage2="base",
    direct="base",
    append="stage2",
    canonical="direct",
    canonical_all="append",
    delete="base",
    proxy="base",
    win="delete",
    win_stage2="win",
    win_direct="win",
    win_all="win_stage2",
)
ARMS = list(PARENT) + [name + "_nms" for name in PARENT]
FLOORS = (0.001, 0.10, 0.15)
# p, pair, score, within-class rank, duplicate50, duplicate75, then ten assignments.
LABEL = 6


def first_only(group):
    return np.sort(np.unique(group, axis=0, return_index=True)[1])


def decoders(dense, first, pair):
    scores = dense[4:].T
    flat = scores.ravel()
    keys = np.flatnonzero(flat >= np.float32(0.001))
    canonical = keys[np.argsort(-flat[keys], kind="stable")]
    base = pair[flat[pair] >= np.float32(0.001)]
    extra = canonical[~np.isin(canonical, base)]
    full = np.r_[base, extra]
    np.testing.assert_array_equal(flat[full], flat[canonical])
    assert len(base) == min(300, len(full))
    assert not len(extra) or (len(base) == 300 and flat[extra[0]] < np.float32(0.10))
    selected = np.isin(full // 80, first)
    stage2 = full[selected]
    np.testing.assert_array_equal(stage2[:300], base)
    winners = full[scores[full // 80].argmax(1) == full % 80]
    win = winners[np.isin(winners // 80, first)]
    return dict(
        base=base,
        stage2=stage2,
        direct=full[:300],
        append=full,
        canonical=canonical[:300],
        canonical_all=canonical,
        delete=base[first_only(base // 80)],
        proxy=base[first_only(dense[:4, base // 80].T)],
        win=win[:300],
        win_stage2=win,
        win_direct=winners[:300],
        win_all=winners,
    )


def restore(dense, item):
    # Vectorized historical ranked_rows and boxes_for_image on every position.
    rows = np.zeros((dense.shape[1], 7), np.float32)
    left, right = dense[:2].T, dense[2:4].T
    rows[:, 3:5], rows[:, 5:] = (left + right) * 0.5, right - left
    w, h = item["width"], item["height"]
    dw, dh = [round(1280 * n / max(w, h)) for n in (w, h)]
    raw = corners(rows).astype(float)
    raw -= [(1280 - dw) // 2, (1280 - dh) // 2] * 2
    raw *= [w / dw, h / dh] * 2
    clipped = np.clip(raw, 0, [w, h, w, h])
    for boxes in (raw, clipped):
        boxes[:, 2:] -= boxes[:, :2]
    return rows, raw, clipped


def match(p, keys, boxes, scores, metric):
    """Reuse COCOeval's matching at all ten IoUs, retaining the full category tail."""
    image = images[p]["id"]
    data = np.zeros((len(keys), LABEL + 10))
    data[:, :3] = np.column_stack((np.full(len(keys), p), keys, scores[keys]))
    labels = keys % 80
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        category = categories[label]
        group = image, category
        data[idx, 3] = np.arange(len(idx))
        if not metric._gts[group]:
            continue
        metric._dts[group] = [
            dict(
                id=int(i + 1),
                bbox=box.tolist(),
                area=box[2] * box[3],
                score=scores[keys[i]],
            )
            for i, box in zip(idx, boxes[keys[idx] // 80], strict=True)
        ]
        metric.params.maxDets = [len(idx)]
        overlap = metric.computeIoU(*group)
        metric.ious[group] = overlap
        rec = metric.evaluateImg(*group, metric.params.areaRng[0], len(idx))
        assert np.array_equal(rec["dtIds"], idx + 1)
        targets = np.where(rec["dtIgnore"], -1, rec["dtMatches"]).T
        data[idx, LABEL:] = targets
        regular = [not g["ignore"] for g in metric._gts[group]]
        for t, level in enumerate((0.5, 0.75)):
            data[idx, 4 + t] = (targets[:, 5 * t] == 0) & (
                overlap[:, regular] >= level
            ).any(1)
    return data


def overlap(boxes, gt):
    return np.asarray(iou(boxes, [gt], [0])).ravel()


def support(dense, first, raw, boxes, item, paths, parents, results):
    scores = dense[4:].T
    maximum = scores.max(1)
    winners = scores.argmax(1)
    for category, gt, level in old.get(item["id"], []):
        label = categories.index(category)
        target = truth.anns[gt]["bbox"]
        threshold = level / 100
        column = LABEL + (level - 50) // 5
        before = overlap(raw, target)
        after = overlap(boxes, target)
        near = after.argmax()
        offset = boxes[near] - target
        eligible = np.flatnonzero(after >= threshold)
        correct = scores[:, label]
        rival = np.delete(scores[eligible], label, axis=1).max(1)
        row = dict(
            image=item["id"],
            category=category,
            gt=gt,
            iou=level,
            persistent=int(gt in persistent and level == 50),
            target=" ".join(map(str, target)),
            best_raw=before.max(),
            best_iou=after[near],
            closest=near,
            dx=offset[0] + offset[2] / 2,
            dy=offset[1] + offset[3] / 2,
            dw=offset[2],
            dh=offset[3],
            geometric=len(eligible),
            raw_count=np.sum(before >= threshold),
            rival_max=rival.max(initial=-1),
            winner_max=correct[eligible[winners[eligible] == label]].max(initial=-1),
        )
        best = -1
        fields = dict.fromkeys(
            (
                "anchor",
                "stride",
                "score",
                "box",
                "winner",
                "gap",
                "label_rank",
                "position_rank",
                "global_rank",
                "category_rank",
                "position_ties",
                "pair_ties",
                "selected",
            ),
            -1,
        )
        if len(eligible):
            j = correct[eligible].argmax()
            a = eligible[j]
            best = a * 80 + label
            value = correct[a]
            fields.update(
                anchor=a,
                stride=8 if a < 25600 else 16 if a < 32000 else 32,
                score=value,
                box=" ".join(map(str, boxes[a])),
                winner=categories[winners[a]],
                gap=float(value - rival[j]),
                label_rank=1 + np.sum(scores[a] > value),
                position_rank=1 + np.sum(maximum > maximum[a]),
                global_rank=1 + np.sum(scores > value),
                category_rank=1 + np.sum(correct > value),
                position_ties=np.sum(maximum == maximum[a]),
                pair_ties=np.sum(scores == value),
                selected=int(a in first),
            )
        row.update(fields)
        # Each path records survival of ANY qualifying pair. The best pair's
        # disposition and the actual winning key can be different.
        for name in ARMS:
            data = results[name]
            source = name.removesuffix("_nms")
            group = data[data[:, 1].astype(int) % 80 == label]
            keys = group[:, 1].astype(int)
            winning = np.flatnonzero(group[:, column] == gt)
            assignment = int(keys[winning[0]]) if len(winning) else -1
            index = np.flatnonzero(keys == best)
            rank = int(group[index[0], 3]) if len(index) else -1
            matched = int(group[index[0], column]) if len(index) else -2
            suppressor = parents[source].get(best, -1) if name != source else -1
            viable = after[keys // 80] >= threshold
            pre = paths[source]
            pre = pre[(pre % 80 == label) & (after[pre // 80] >= threshold)]
            status = ""
            for floor in np.float32(FLOORS):
                ok = eligible[correct[eligible] >= floor]
                keep = viable & (group[:, 2] >= floor)
                if not len(eligible):
                    code = "L"
                elif not len(ok):
                    code = "R" if row["rival_max"] >= floor else "S"
                elif (
                    source in ("base", "stage2", "win", "win_stage2", "delete", "proxy")
                    and not np.isin(ok, first).any()
                ):
                    code = "P"
                elif source.startswith("win") and not np.any(
                    winners[
                        ok[np.isin(ok, first)]
                        if source in ("win", "win_stage2")
                        else ok
                    ]
                    == label
                ):
                    code = "W"
                elif (
                    source in ("delete", "proxy")
                    and not np.isin(ok * 80 + label, paths["base"]).any()
                ):
                    code = "K"
                elif not np.any(correct[pre // 80] >= floor):
                    code = "W" if source in ("delete", "proxy") else "K"
                elif not keep.any():
                    code = "N"
                elif not np.any(keep & (group[:, 3] < 100)):
                    code = "T"
                elif np.any(keep & (group[:, 3] < 100) & (group[:, column] == gt)):
                    code = "H"
                else:
                    code = "A"
                status += code
            row[name] = status
            row[name + "_trace"] = f"{suppressor}/{rank}/{matched}/{assignment}"
        yield row


def process(record):
    p = int(record["position"])
    item = images[p]
    image = item["id"]
    with np.load(SOURCE / "dense" / f"{image}.npz") as arrays:
        dense, first, second = (arrays[k] for k in ("dense", "positions", "pairs"))
    pair = first[second // 80] * 80 + second % 80
    paths = decoders(dense, first, pair)
    padded, raw, boxes = restore(dense, item)
    valid = (boxes[:, 2:] > 0).all(1)
    scores = dense[4:].T.ravel()
    metric = COCOeval(iouType="bbox")
    for ann in truth.imgToAnns[image]:
        ann["ignore"] = ann["iscrowd"]
        metric._gts[image, ann["category_id"]].append(ann)
    results, cache, parents = {}, {}, {}
    for name, keys in paths.items():
        rows = padded[keys // 80]
        rows[:, :3] = np.column_stack((keys, keys % 80, scores[keys]))
        kept, parent = suppress(rows)
        parents[name] = dict(zip(keys[parent >= 0], keys[parent[parent >= 0]]))
        for arm, indices in ((name, keys), (name + "_nms", kept[:, 0].astype(int))):
            selected = indices[valid[indices // 80]]
            signature = selected.tobytes()
            if signature not in cache:
                cache[signature] = match(p, selected, boxes, scores, metric)
            results[arm] = cache[signature]
    summary = dict(
        image=image,
        empty=np.sum(~valid),
        empty_pairs=np.sum(~valid[paths["append"] // 80]),
        **{k: len(v) for k, v in paths.items()},
    )
    traces = list(support(dense, first, raw, boxes, item, paths, parents, results))
    return results, traces, summary, pair


def run(inputs):
    global truth, images, categories, old, persistent
    assert digest(inputs / "manifest.json") == MANIFEST
    manifest = json.loads((inputs / "manifest.json").read_text())
    assert digest(inputs / "instances_val2017.json") == manifest["annotations"]
    assert digest("val_nms.so") == digest(SOURCE / "val_nms.so")
    images = manifest["images"]
    truth = COCO(str(inputs / "instances_val2017.json"))
    categories = sorted(truth.cats)
    old = {}
    for row in np.loadtxt(
        OUT.parent / "endpoints/gt-0.15.csv", delimiter=",", skiprows=1, dtype=int
    ):
        for j, level in ((3, 50), (8, 75)):
            if row[j] >= 0:
                old.setdefault(row[0], []).append((*row[1:3], level))
    sample = rows("candidates/sample.csv")
    persistent = {
        int(r["gt"])
        for r in rows("candidates/loss_trace.csv")
        if r["status_001"] != "matched"
    }
    traces, counts = [], []
    blocks = {name: [] for name in ARMS}
    pairs = np.full((5000, 300), -1)
    with get_context("fork").Pool(5) as pool:
        for record, (results, trace, summary, pair) in zip(
            sample, pool.imap(process, sample), strict=True
        ):
            traces.extend(trace)
            counts.append(summary)
            pairs[int(record["position"])] = pair
            for name in ARMS:
                blocks[name].append(results[name])
    for arm, parts in blocks.items():
        data = np.vstack(parts)
        np.save("dense_" + arm + ".npy", data)
        if arm in ("base", "proxy_nms"):
            archived = np.load(
                ("returned" if arm == "base" else "geometry_nms") + ".npy"
            )
            p, r = archived[:, :2].T
            keep = (pairs[p, r] >= 0) & (
                np.load("audit.npz")["raw"][p, r, 4] >= np.float32(0.001)
            )
            expected = np.column_stack((p, pairs[p, r], archived[:, 2:]))[keep]
            actual = data[:, [0, 1, 3, *range(LABEL, LABEL + 10)]]
            np.testing.assert_array_equal(
                actual[np.lexsort(actual[:, :2].T)],
                expected[np.lexsort(expected[:, :2].T)],
            )
    np.save("pair.npy", pairs)
    table(OUT / "paths.csv", traces)
    table(OUT / "counts.csv", counts)


if __name__ == "__main__":
    with redirect_stdout(None):
        run(Path(sys.argv[1]))
