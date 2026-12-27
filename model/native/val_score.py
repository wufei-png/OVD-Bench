"""Replay paired archives and pool COCO evaluation records across image shards."""

import argparse
import ctypes
import json
import time
from collections import defaultdict
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from paired import (
    SCORES,
    SETTINGS,
    assignment,
    checked,
    digest,
    groups,
    replay,
    require,
    shards,
    table,
    verify_shard,
    write_json,
)
from postprocess import nms
from quality import boxes_for_image


@lru_cache
def kernel():
    function = ctypes.CDLL(str(Path("val_nms.so").resolve())).suppress
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    function.restype = None
    return function


def suppress(rows):
    require(
        rows.dtype == np.float32
        and rows.shape == (len(rows), 7)
        and rows.flags.c_contiguous,
        "Invalid rows",
    )
    require(
        not len(rows) or (rows[:, 1].min() >= 0 and rows[:, 1].max() < 80),
        "Label out of range",
    )
    order = np.argsort(-rows[:, 2], kind="stable").astype(np.int32)
    parent = np.empty(len(rows), np.int32)
    kernel()(rows.ctypes.data, order.ctypes.data, len(order), parent.ctypes.data)
    return rows[order[parent[order] < 0]], parent


def restored(rows, item, categories):
    results = boxes_for_image(rows, item)
    if len(results) != len(rows):
        rows = [row for row in rows if boxes_for_image(row[None], item)]
    for detection, row in zip(results, rows, strict=True):
        detection["category_id"] = categories[detection["category_id"] - 1]
        detection["location"] = int(row[0])
    return results


def evaluate(truth, ids, categories, predictions):
    if predictions:
        detected = truth.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = dict(truth.dataset, annotations=[])
        detected.createIndex()
    metric = COCOeval(truth, detected, "bbox")
    params = metric.params
    params.catIds = categories
    params.imgIds = ids
    params.areaRng, params.areaRngLbl, params.maxDets = (
        params.areaRng[:1],
        ["all"],
        [100],
    )
    metric.evaluate()
    return metric


def metrics(metric):
    metric.accumulate()
    precision = metric.eval["precision"][:, :, :, 0, 0]
    recall = metric.eval["recall"][:, :, 0, 0]

    def mean(values):
        selected = values[values >= 0]
        return float(selected.mean() * 100) if selected.size else None

    return dict(
        ap=mean(precision),
        ap50=mean(precision[0]),
        ap75=mean(precision[5]),
        ar100=mean(recall),
    )


class Pool:
    def __init__(self, truth, ids, categories, thresholds=(0, 5)):
        self.truth = truth
        self.ids = sorted(ids)
        self.categories = categories
        self.seen = set()
        self.records = {}
        self.ledger = {}
        self.thresholds = tuple(thresholds)
        self.false = defaultdict(lambda: [0] * len(self.thresholds))
        self.metric = None

    def add(self, ids, predictions):
        require(
            len(set(ids)) == len(ids) and self.seen.isdisjoint(ids), "Duplicate shard"
        )
        self.seen.update(ids)
        metric = evaluate(self.truth, ids, self.categories, predictions)
        self.metric = metric
        for record in metric.evalImgs:
            if record is None:
                continue
            image, category = record["image_id"], record["category_id"]
            key = image, category
            matches = record["gtMatches"]
            for index, annotation in enumerate(record["gtIds"]):
                if record["gtIgnore"][index]:
                    continue
                self.ledger[image, category, annotation] = [
                    metric.cocoDt.anns[int(matches[thr, index])]["location"]
                    if matches[thr, index]
                    else -1
                    for thr in self.thresholds
                ]
            for column, thr in enumerate(self.thresholds):
                accepted = ~record["dtIgnore"][thr]
                matched = record["dtMatches"][thr] != 0
                require(
                    np.sum(accepted & matched)
                    == np.sum((matches[thr] != 0) & (record["gtIgnore"] == 0)),
                    key,
                )
                self.false[key][column] = int(np.sum(accepted & ~matched))
            self.records[key] = dict(
                dtMatches=record["dtMatches"] != 0,
                dtScores=np.array(record["dtScores"], np.float32),
                gtIgnore=record["gtIgnore"],
                dtIgnore=record["dtIgnore"],
            )

    def finish(self):
        require(sorted(self.seen) == self.ids, "Incomplete score coverage")
        expected = {
            (ann["image_id"], ann["category_id"], ann["id"])
            for ann in self.truth.anns.values()
            if ann["image_id"] in self.seen
            and ann["category_id"] in self.categories
            and not ann["iscrowd"]
            and 0 <= ann["area"] <= 1e10
        }
        require(self.ledger.keys() == expected, "Eligibility mismatch")
        metric = self.metric
        metric.params.imgIds = self.ids
        metric._paramsEval.imgIds = self.ids
        metric.evalImgs = [
            self.records.get((number, category))
            for category in self.categories
            for number in self.ids
        ]
        return metrics(metric)

    def save(self, path, bootstrap):
        matches = np.array(
            [(*key, *value) for key, value in sorted(self.ledger.items())], np.int64
        ).reshape(-1, 3 + len(self.thresholds))
        fp = np.array(
            [(*key, *value) for key, value in sorted(self.false.items()) if any(value)],
            np.int64,
        ).reshape(-1, 2 + len(self.thresholds))
        payload = dict(matches=matches, fp=fp)
        if bootstrap:
            for category in self.categories:
                records = [
                    (number, self.records[number, category])
                    for number in self.ids
                    if (number, category) in self.records
                ]
                if not records:
                    continue
                payload[f"gt{category}"] = np.array(
                    [
                        (number, np.count_nonzero(record["gtIgnore"] == 0))
                        for number, record in records
                    ]
                )
                payload[f"ids{category}"] = np.concatenate(
                    [
                        np.full(len(record["dtScores"]), number, np.int64)
                        for number, record in records
                    ]
                )
                scores = np.concatenate([record["dtScores"] for _, record in records])
                payload[f"scores{category}"] = scores
                payload[f"status{category}"] = np.concatenate(
                    [
                        np.where(record["dtIgnore"], -1, record["dtMatches"]).astype(
                            np.int8
                        )
                        for _, record in records
                    ],
                    axis=1,
                )
        np.savez(path, **payload)


def filename(setting, cutoff, sample=False):
    return f"{setting.name}-{cutoff:g}" + ("-floor" if sample else "")


def score_one(run, images, setting, truth, folder):
    begin = time.monotonic()
    categories = sorted(truth.cats)[: setting.active]
    ids = [item["id"] for item in images]
    minimums = SCORES if setting.family == "A" else (0.15,)
    pools = {
        (threshold, False): Pool(truth, ids, categories)
        for threshold in (*minimums, 0.001)
    }
    for threshold in (0.001, 0.0001):
        pools[threshold, True] = Pool(truth, ids[:256], categories)
    counts = defaultdict(lambda: np.zeros(3, np.int64))
    for start, items in shards(images):
        path = run / setting.group / str(start) / (setting.case + ".npz")
        predictions = defaultdict(list)
        for index, (number, dense, labels, direct, kept) in enumerate(
            checked(path, items)
        ):
            item = items[index]
            require(labels.max() < setting.active and number == item["id"], path)
            require(np.array_equal(suppress(direct)[0], kept), "NMS parity")
            for threshold in (*minimums, 0.001, 0.0001):
                sample = start + index < 256
                if threshold == 0.0001 and not sample:
                    continue
                rows = replay(dense, labels, threshold)
                selected = suppress(rows)[0]
                if start + index < 64:
                    require(
                        np.array_equal(nms(rows), selected),
                        f"Replay drift {path} {number} {threshold}",
                    )
                converted = restored(selected, item, categories)
                if threshold == 0.15:
                    require(
                        converted == restored(kept, item, categories),
                        "Restored output drift",
                    )
                for key in ((threshold, False), (threshold, True)):
                    if key not in pools or (key[1] and not sample):
                        continue
                    predictions[key].extend(converted)
                    counts[key] += (
                        len(rows),
                        len(selected),
                        len(selected) - len(converted),
                    )
        for key, pool in pools.items():
            numbers = (
                ids[start : start + len(items)]
                if not key[1]
                else ids[:256][start : start + len(items)]
            )
            if numbers:
                pool.add(numbers, predictions[key])
    summary = []
    for key, pool in pools.items():
        threshold, sample = key
        values = pool.finish()
        name = filename(setting, threshold, sample)
        pool.save(
            folder / (name + ".npz"),
            threshold == 0.15
            and (
                setting.family == "A"
                or (setting.family == "B" and setting.backend == "trt16")
            ),
        )
        candidates, boxes, drops = map(int, counts[key])
        summary.append(
            dict(
                setting=setting.name,
                cutoff=threshold,
                scope="floor" if sample else "main",
                images=len(pool.ids),
                candidates=candidates,
                boxes=boxes,
                clipped_empty=drops,
                **values,
            )
        )
    write_json(folder / (setting.name + ".json"), summary)
    return time.monotonic() - begin


def run_score(run, pilot=False, selected=None):
    images = assignment(run, pilot)
    folder = run / "scores"
    folder.mkdir(exist_ok=True)
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    for group in groups():
        base = group[0].group
        if selected and base != selected:
            continue
        for start, items in shards(images):
            verify_shard(
                run / base / str(start),
                run,
                items,
                [setting.case + ".npz" for setting in group],
            )
        for setting in group:
            marker = folder / (setting.name + ".done")
            if marker.exists():
                for name, sha in json.loads(marker.read_text()).items():
                    require(digest(folder / name) == sha, name)
                continue
            with redirect_stdout(None):
                seconds = score_one(run, images, setting, truth, folder)
            files = [
                folder / (setting.name + ".json"),
                *folder.glob(setting.name + "-*.npz"),
            ]
            write_json(marker, {path.name: digest(path) for path in files})
            print(setting.name, round(seconds, 3), flush=True)
    if not selected:
        table(
            folder / "ap.csv",
            (
                row
                for name in SETTINGS
                for row in json.loads((folder / (name + ".json")).read_text())
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--group")
    args = parser.parse_args()
    run_score(args.run, args.pilot, args.group)
