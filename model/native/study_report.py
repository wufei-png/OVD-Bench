"""Score the local candidate archives or rebuild summaries from public CSVs."""

import argparse
import csv
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np

from attention_boxes import match
from postprocess import nms
from prompts import COUNTS

MODELS = ("world", "yoloe")
BACKENDS = ("ort32", "ort16", "trt16")
SIZES = (1, 2, 4, 8)
KEYS = ("model", "backend", "k", "reference", "variant")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparisons(study):
    for model in MODELS:
        for backend in BACKENDS:
            if study == "batch":
                for size in SIZES:
                    yield model, backend, 80, "1", str(size)
                    if backend != "ort32":
                        yield model, backend, 80, "ort32-1", str(size)
                continue
            for count in COUNTS:
                for variant in ("zero", "repeat"):
                    yield model, backend, count, "exact", variant
                if model == "world":
                    for reference, variant in (
                        ("exact", "mask"),
                        ("zero", "zero_control"),
                        ("repeat", "repeat_control"),
                        ("mask", "zero_control"),
                        ("mask", "repeat_control"),
                    ):
                        yield model, backend, count, reference, variant
                else:
                    yield model, backend, count, "zero", "repeat"


def difference(reference, variant):
    left, right = [
        {tuple(row[:2]): float(row[2]) for row in rows} for rows in (reference, variant)
    ]
    shared = left.keys() & right.keys()
    before, after = nms(reference), nms(variant)
    baseline, current = [set(map(tuple, rows[:, :2])) for rows in (before, after)]
    return dict(
        changed_records=int(not np.array_equal(reference, variant)),
        candidates=len(right),
        lost=len(left.keys() - right.keys()),
        added=len(right.keys() - left.keys()),
        shared=len(shared),
        max_score_delta=max(
            (abs(left[key] - right[key]) for key in shared), default=""
        ),
        ref_boxes=len(before),
        boxes=len(after),
        lost_nms=len(baseline - current),
        added_nms=len(current - baseline),
        matched_iou50=len(match(before, after)),
    )


def score(study, root):
    data = Path("../80")
    names = sorted(path.stem for path in (data / "images").glob("*.jpg"))
    if len(names) != 128:
        raise ValueError("Expected COCO128")
    if study == "batch":
        from quality import ground_truth, evaluate
        from vocabulary import IDS

        if IDS != tuple(range(80)):
            raise ValueError("Use PROMPTS=80")
        with redirect_stdout(sys.stderr):
            truth = ground_truth(
                argparse.Namespace(images=data / "images", labels=data / "labels"),
                names,
            )
    differences, metrics, timings = [], [], []
    previous = None
    for model, backend, count, reference, variant in comparisons(study):
        prefix = f"{study}-{model}-{backend}"
        if study == "padding":
            prefix += f"-{count}"
        if prefix != previous:
            with np.load(prefix + ".npz") as archive:
                arrays = dict(archive)
            if study == "batch":
                if backend == "ort32":
                    fp32 = {name: arrays[f"1-{name}"] for name in names}
                for row in read(Path(prefix + ".csv")):
                    timings.append(dict(model=model, backend=backend, **row))
            previous = prefix
        for name in names:
            base = (
                fp32[name] if reference == "ort32-1" else arrays[f"{reference}-{name}"]
            )
            result = arrays[f"{variant}-{name}"]
            differences.append(
                dict(
                    model=model,
                    backend=backend,
                    k=count,
                    reference=reference,
                    variant=variant,
                    image=name,
                    **difference(base, result),
                )
            )
        if study == "batch" and reference == "1":
            boxes = {name: nms(arrays[f"{variant}-{name}"]) for name in names}
            with redirect_stdout(sys.stderr):
                values = evaluate(truth, boxes)
            metrics.append(
                dict(
                    model=model,
                    backend=backend,
                    batch=variant,
                    **dict(
                        zip(
                            ("ap", "ap50", "ap75"),
                            np.round(values * 100, 5),
                            strict=True,
                        )
                    ),
                )
            )
    root.mkdir(exist_ok=True)
    write(root / "images.csv", differences)
    if study == "batch":
        write(root / "ap.csv", metrics)
        write(root / "calls.csv", timings)


def summarize(study, rows):
    return summarize_pairs(comparisons(study), rows)


def summarize_pairs(pairs, rows):
    groups = {tuple(map(str, key)): {} for key in pairs}
    names = sorted({row["image"] for row in rows})
    if len(names) != 128:
        raise ValueError("Expected 128 images")
    for row in rows:
        key = tuple(row[field] for field in KEYS)
        if key not in groups or row["image"] in groups[key]:
            raise ValueError(row)
        shared, candidates, added = (
            int(row[field]) for field in ("shared", "candidates", "added")
        )
        boxes, baseline, matched = (
            int(row[field]) for field in ("boxes", "ref_boxes", "matched_iou50")
        )
        if (
            shared + added != candidates
            or not 0 <= matched <= min(boxes, baseline)
            or boxes - baseline != int(row["added_nms"]) - int(row["lost_nms"])
            or bool(shared) != bool(row["max_score_delta"])
            or (shared and not 0 <= float(row["max_score_delta"]) <= 1)
        ):
            raise ValueError(row)
        groups[key][row["image"]] = row
    summary = []
    for key, group in groups.items():
        if len(group) != len(names):
            raise ValueError(f"Incomplete comparison {key}")
        totals = {
            field: sum(int(row[field]) for row in group.values())
            for field in (
                "changed_records",
                "candidates",
                "lost",
                "added",
                "shared",
                "ref_boxes",
                "boxes",
                "lost_nms",
                "added_nms",
                "matched_iou50",
            )
        }
        deltas = [
            float(row["max_score_delta"])
            for row in group.values()
            if row["shared"] != "0"
        ]
        summary.append(
            dict(
                zip(KEYS, key, strict=True),
                changed_ids=sum(
                    bool(int(row["lost"]) + int(row["added"])) for row in group.values()
                ),
                changed_nms=sum(
                    bool(int(row["lost_nms"]) + int(row["added_nms"]))
                    for row in group.values()
                ),
                changed_count=sum(
                    row["ref_boxes"] != row["boxes"] for row in group.values()
                ),
                max_score_delta=max(deltas, default=""),
                **totals,
            )
        )
    return summary


def schedule(names):
    for block in range(4):
        for round_id in range(4):
            for position in range(4):
                size = SIZES[(block + round_id + position) % 4]
                for start in range(block * 32, block * 32 + 32, size):
                    yield (block, round_id, position, size), names[start : start + size]


def latency(rows, differences):
    names = sorted({row["image"] for row in differences})
    counts = {
        (row["model"], row["backend"], int(row["variant"]), row["image"]): (
            int(row["candidates"]),
            int(row["boxes"]),
        )
        for row in differences
        if row["reference"] == "1"
    }
    calls = iter(rows)
    summary = []
    for model in MODELS:
        for backend in BACKENDS:
            samples = {size: [] for size in SIZES}
            for (block, round_id, position, size), group in schedule(names):
                row = next(calls, None)
                expected = dict(
                    model=model,
                    backend=backend,
                    block=block,
                    round=round_id,
                    position=position,
                    batch=size,
                    first_image=group[0],
                )
                if not row or any(
                    row[key] != str(value) for key, value in expected.items()
                ):
                    raise ValueError(f"Unexpected call, expected {expected}")
                selected = [counts[model, backend, size, name] for name in group]
                if tuple(map(sum, zip(*selected))) != (
                    int(row["candidates"]),
                    int(row["boxes"]),
                ):
                    raise ValueError(row)
                ordered, end = float(row["ordered_us"]), float(row["nms_end_us"])
                if not 0 < ordered <= end < np.inf:
                    raise ValueError(row)
                samples[size].append((ordered, end))
            single = np.array(samples[1]).reshape(16, 32, 2).sum(axis=1)
            for size, times in samples.items():
                for index, stage in enumerate(("ordered", "nms_end")):
                    values = np.array(times)[:, index]
                    totals = values.reshape(16, 32 // size).sum(axis=1)
                    median, tail = np.percentile(values, [50, 95])
                    summary.append(
                        dict(
                            model=model,
                            backend=backend,
                            batch=size,
                            stage=stage,
                            calls=len(values),
                            images=len(values) * size,
                            p50_ms=round(median / 1000, 4),
                            p95_ms=round(tail / 1000, 4),
                            mean_ms_per_image=round(values.mean() / size / 1000, 4),
                            images_per_s=round(1e6 * size / values.mean(), 3),
                            faster_groups=int((totals < single[:, index]).sum())
                            if size != 1
                            else "",
                        )
                    )
    if next(calls, None) is not None:
        raise ValueError("Extra calls")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("padding", "batch"))
    parser.add_argument("--summarize", type=Path, help="Read CSVs in this directory")
    args = parser.parse_args()
    folder = args.summarize or Path(args.study)
    if not args.summarize:
        score(args.study, folder)
    images = read(folder / "images.csv")
    write(folder / "agreement.csv", summarize(args.study, images))
    if args.study == "batch":
        write(folder / "latency.csv", latency(read(folder / "calls.csv"), images))
