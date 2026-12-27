"""Report fixed operating points and breakpoint widths from a sealed four-arm score."""

import argparse
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from blank_report import rows
from blank_rules import AP_DRAWS, DRAWS, SEED, loss_cells, segments, signed
from blank_run import ARMS, ENDS, read
from blank_score import COHORTS, EDGES_ALL
from empty_replay import FLOORS, IOU
from padding_study import CHANNEL_IDS
from paired import ROOT, digest, require, table, write_json
from val_stats import interval, resample_ap, weights

EDGES = [(ARMS.index(left), ARMS.index(right)) for left, right in EDGES_ALL]


def estimates(draws, counts):
    matrix = np.column_stack(counts).astype(np.float64)
    active = matrix.any(axis=1)
    return (draws[:, active] @ matrix[active]).T


def bounds(row, name, values, denominator=None):
    if denominator is not None:
        values = np.divide(
            values, denominator, out=np.full_like(values, np.nan), where=denominator > 0
        )
    low, high, valid = interval(values[1:])
    row[name] = values[0] if np.isfinite(values[0]) else None
    row[name + "_low"], row[name + "_high"], row[name + "_valid"] = low, high, valid


def widths(meta, scores):
    counts = defaultdict(list)
    for before, first, rest, after in scores.astype(np.float64).T:
        parts = {
            cell: high - low
            for low, high, _, cell in segments(before, first, rest, after)
        }
        for cell, width in parts.items():
            counts[cell].append(width)
        if parts:
            counts["any"].append(sum(parts.values()))
            if parts.keys() - {"01"}:
                counts["exception"].append(
                    sum(width for cell, width in parts.items() if cell != "01")
                )
        for name, left, right in (("masked", before, rest), ("admitted", first, after)):
            for low, high, _, _ in segments(left, left, left, right):
                counts[name].append(high - low)
    for name in ("00", "01", "10", "11", "any", "exception", "masked", "admitted"):
        values = counts[name]
        yield dict(
            **meta,
            event=name,
            ever=len(values),
            width=sum(values),
            median=np.median(values) if values else None,
            maximum=max(values, default=None),
        )


def losses(meta, group, mask, data, cluster, draws):
    cells, same, score, box = data
    hit = cells["01"] | cells["11"]
    selected = {name: value & mask for name, value in cells.items()}
    outcomes = dict(
        sufficient=mask & (cells["00"] | cells["01"]),
        rescued=mask & hit,
        exception=mask & ~cells["01"],
        original=mask & hit & (same >= 0),
        prediction=mask & hit & (same >= 1),
        active=mask & hit & (same == 2),
    )
    row = dict(
        **meta,
        group=group,
        lost=int(mask.sum()),
        images=np.count_nonzero(cluster(mask)),
        **{"cell_" + name: int(value.sum()) for name, value in selected.items()},
        exception_images=np.count_nonzero(cluster(outcomes["exception"])),
        score_negative=int((score[mask] < 0).sum()),
        score_positive=int((score[mask] > 0).sum()),
        score_median_abs=np.median(abs(score[mask])) if mask.any() else None,
        box_changed=int((box[mask] > 0).sum()),
        box_median_max=np.median(box[mask]) if mask.any() else None,
    )
    total, *values = estimates(
        draws, [cluster(mask), *(cluster(value) for value in outcomes.values())]
    )
    for name, value in zip(outcomes, values, strict=True):
        row[name] = int(value[0])
        bounds(row, name + "_rate", value, total)
    return row


def compare(meta, hits, lost, exact, false, cluster, draws, output):
    for left, right in EDGES:
        source, target = hits[left], hits[right]
        loss = source & ~target
        gain = ~source & target
        both = source & target
        quality = exact[left, right]
        fp0, fp1 = false[left], false[right]
        row = dict(
            **meta,
            left=ARMS[left],
            right=ARMS[right],
            eligible=len(source),
            source=int(source.sum()),
            target=int(target.sum()),
            lost=int(loss.sum()),
            lost_images=np.count_nonzero(cluster(loss)),
            outside=int((loss & ~lost).sum()),
            gained=int(gain.sum()),
            both=int(both.sum()),
            substitutions=int((both & (quality < 0)).sum()),
            prediction=int((both & (quality >= 1)).sum()),
            active=int((both & (quality == 2)).sum()),
            fp0=int(fp0.sum()),
            fp1=int(fp1.sum()),
        )
        denominator, dropped, gained, fp = estimates(
            draws, [cluster(source), cluster(loss), cluster(gain), fp1 - fp0]
        )
        bounds(row, "loss_rate", dropped, denominator)
        bounds(row, "delta_hits", gained - dropped)
        bounds(row, "delta_fp", fp)
        output["edges"].append(row)
    before, first, rest, after = hits
    delta = signed(hits)
    row = dict(
        **meta,
        eligible=len(before),
        intermediate_lost=int((before & after & ~(first & rest)).sum()),
        intermediate_gained=int((~before & ~after & (first | rest)).sum()),
        **{f"sign_{value}": int((delta == value).sum()) for value in range(-2, 3)},
    )
    gt, fp = estimates(draws, [cluster(delta), signed(false)])
    bounds(row, "delta_hits", gt)
    bounds(row, "delta_fp", fp)
    output["interactions"].append(row)


def population(meta, entries, indices, fp, draws, output):
    scores = np.array(
        [[row["score_" + arm] for row in entries] for arm in ARMS], np.float32
    )
    exact = {
        (left, right): np.array(
            [int(row[f"exact_{ARMS[left]}_{ARMS[right]}"]) for row in entries]
        )
        for left, right in EDGES
    }
    score, box = (
        np.array([float(row[name] or "nan") for row in entries])
        for name in ("score_interaction", "box_interaction")
    )
    images = np.array([indices[int(row["image"])] for row in entries], int)

    def cluster(values):
        return np.bincount(images, weights=values.astype(float), minlength=len(indices))

    output["widths"].extend(widths(meta, scores))
    high = (scores[0] >= np.float32(0.15)) & (scores[3] < np.float32(0.15))
    for floor in FLOORS:
        setting = dict(**meta, floor=floor)
        cells = loss_cells(scores, floor)
        lost = np.logical_or.reduce(list(cells.values()))
        data = cells, exact[0, 2], score, box
        subsets = {"all": lost}
        if floor == 0.001:
            subsets.update(persistent=lost & high, new=lost & ~high)
        for group, mask in subsets.items():
            output["losses"].append(losses(setting, group, mask, data, cluster, draws))
        compare(
            setting,
            scores >= np.float32(floor),
            lost,
            exact,
            fp[floor],
            cluster,
            draws,
            output,
        )


def archive_path(folder, cohort, arm, floor):
    return folder / f"{cohort}-{arm}-{floor}.npz"


def summarize(folder, cohort, ids, records, output):
    indices = {number: index for index, number in enumerate(ids)}
    draws = np.vstack([np.ones(len(ids)), weights(len(ids), 1, DRAWS, SEED)])
    false = {}
    for floor in FLOORS:
        values = np.zeros((4, len(CHANNEL_IDS), 2, len(ids)), int)
        for index, arm in enumerate(ARMS):
            with np.load(archive_path(folder, cohort, arm, floor)) as payload:
                for image, category, primary, strict in payload["fp"]:
                    values[index, CHANNEL_IDS.index(category), :, indices[image]] = (
                        primary,
                        strict,
                    )
        false[floor] = values
    for column, iou in enumerate(IOU):
        selected = [
            row
            for row in records
            if int(row["image"]) in indices and float(row["iou"]) == iou
        ]
        for category in (0, *CHANNEL_IDS):
            entries = [
                row
                for row in selected
                if not category or int(row["category"]) == category
            ]
            fp = {
                floor: values[:, CHANNEL_IDS.index(category), column]
                if category
                else values[:, :, column].sum(1)
                for floor, values in false.items()
            }
            population(
                dict(cohort=cohort, iou=iou, category=category),
                entries,
                indices,
                fp,
                draws,
                output,
            )


def bootstrap_ap(task):
    path, ids, expected = task
    draws = np.vstack([np.ones(len(ids)), weights(len(ids), 1, AP_DRAWS, SEED)])
    with np.load(path) as source:
        ap, support = resample_ap(source, ids, 1, draws)
    require(abs(ap[0] - expected) < 1e-6, f"Pooled AP {path.name}")
    return ap, support


def ap_differences(folder, metrics, cohorts, jobs):
    tasks = [
        (
            archive_path(folder, row["cohort"], row["arm"], row["floor"]),
            cohorts[row["cohort"]],
            float(row["ap"]),
        )
        for row in metrics
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        values = {
            (row["cohort"], float(row["floor"]), row["arm"]): result
            for row, result in zip(metrics, pool.map(bootstrap_ap, tasks), strict=True)
        }
    for cohort in cohorts:
        for floor in FLOORS:
            estimates = [values[cohort, floor, arm] for arm in ARMS]
            support = estimates[0][1]
            require(
                all(np.array_equal(counts, support) for _, counts in estimates),
                "AP support",
            )
            arrays = [value for value, _ in estimates]
            comparisons = {
                f"{ARMS[left]}_{ARMS[right]}": arrays[right] - arrays[left]
                for left, right in EDGES
            }
            comparisons["interaction"] = signed(arrays)
            for edge, delta in comparisons.items():
                row = dict(
                    cohort=cohort,
                    floor=floor,
                    edge=edge,
                    classes=support[0],
                    changed_support=int((support[1:] != support[0]).sum()),
                )
                bounds(row, "delta_ap", delta)
                yield row


def report(folder, destination, jobs):
    seal = read(folder / "score.json")
    require(seal["replay"] == digest(ROOT / "tools/blank_score.py"), "Score source")
    for name, sha in seal["files"].items():
        require(digest(folder / name) == sha, name)
    ids = [int(row["image"]) for row in rows(ROOT / "results/paired/images.csv")]
    require(len(ids) == len(set(ids)) == 5000, "Manifest")
    cohorts = dict(zip(COHORTS, (ids[:64], ids[64:], ids), strict=True))
    output = defaultdict(list)
    records = rows(folder / "breakpoints.csv")
    for cohort, images in cohorts.items():
        summarize(folder, cohort, images, records, output)
    for group, floor, total in (
        ("all", 0.15, 5273),
        ("persistent", 0.001, 240),
        ("new", 0.001, 1437),
    ):
        selected = [
            row["lost"]
            for row in output["losses"]
            if row["cohort"] == "All"
            and row["category"] == 0
            and row["iou"] == 0.5
            and row["floor"] == floor
            and row["group"] == group
        ]
        require(selected == [total], group)
    metrics = rows(folder / "metrics.csv")
    reference = {
        (row["name"], row["cutoff"]): row
        for row in rows(ROOT / "results/invariance/ap.csv")
        if row["images"] == "5000"
    }
    for row in metrics:
        if row["cohort"] == "All" and row["arm"] in ENDS:
            expected = reference[
                ("mask", "empty")[ENDS.index(row["arm"])], row["floor"]
            ]
            require(
                all(
                    abs(float(row[key]) - float(expected[key])) < 1e-6
                    for key in ("ap", "ap50", "ap75", "ar100")
                ),
                "Historical pooled AP",
            )
    output["ap"] = list(ap_differences(folder, metrics, cohorts, jobs))
    destination.mkdir()
    for name in ("breakpoints.csv", "metrics.csv"):
        shutil.copyfile(folder / name, destination / name)
    for name, records in output.items():
        table(destination / f"{name}.csv", records)
    write_json(
        destination / "evidence.json",
        dict(
            **{
                key: seal[key]
                for key in (
                    "revision",
                    "pilot",
                    "reference",
                    "seal",
                    "seconds",
                    "text",
                    "replay",
                )
            },
            score=digest(folder / "score.json"),
            seed=SEED,
            draws=DRAWS,
            ap_draws=AP_DRAWS,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    report(**vars(parser.parse_args()))
