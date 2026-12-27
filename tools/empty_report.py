"""Join v1.18 GT trajectories, decoder swaps, D64 exposure and timing order."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from empty_replay import FACTORS, FLOORS, IOU, SWAPS, inverse, ledger
from invariance_report import group, read
from paired import ROOT, digest, require, table

PUBLIC = ROOT / "results/invariance"
CASES = ("mask", "empty")


def transitions(run):
    books = {
        (name, floor): ledger(run, name, floor) for name in CASES for floor in FLOORS
    }
    columns = {}
    for (name, floor), (matches, _) in books.items():
        columns[name, floor] = {
            (image, category, annotation): pair
            for image, entries in matches.items()
            for (category, annotation), pair in entries.items()
        }
    keys = columns["mask", 0.15].keys()
    require(all(values.keys() == keys for values in columns.values()), "GT keys")
    rows = []
    for key in sorted(keys):
        for column, iou in enumerate(IOU):
            before, after, low, variant = [
                columns[name, floor][key][column] for floor in FLOORS for name in CASES
            ]
            require(
                (before < 0 or before == low) and (after < 0 or after == variant),
                "Non-nested match",
            )
            rows.append(
                dict(
                    image=key[0],
                    category=key[1],
                    annotation=key[2],
                    iou=iou,
                    mask=before,
                    empty=after,
                    mask_low=low,
                    empty_low=variant,
                )
            )
    summary = []
    for (iou,), entries in group(rows, "iou").items():
        for category in (0, 1, 62, 84, 44, 47):
            selected = [
                row for row in entries if not category or row["category"] == category
            ]
            initial = [row for row in selected if row["mask"] >= 0 > row["empty"]]
            missed = [
                row for row in selected if row["mask_low"] >= 0 > row["empty_low"]
            ]
            shared = [
                row for row in selected if min(row["mask_low"], row["empty_low"]) >= 0
            ]
            summary.append(
                dict(
                    iou=iou,
                    category=category,
                    eligible=len(selected),
                    lost_high=len(initial),
                    recovered_same=sum(
                        row["mask"] == row["empty_low"] for row in initial
                    ),
                    recovered_other=sum(
                        row["mask"] != row["empty_low"] >= 0 for row in initial
                    ),
                    persistent=sum(row["empty_low"] < 0 for row in initial),
                    new=sum(row["mask"] < 0 for row in missed),
                    lost_low=len(missed),
                    gained_low=sum(
                        row["mask_low"] < 0 <= row["empty_low"] for row in selected
                    ),
                    both_low=len(shared),
                    replaced_low=sum(
                        row["mask_low"] != row["empty_low"] for row in shared
                    ),
                    **{
                        f"{name}_fp_{floor}": sum(
                            values[IOU.index(iou)]
                            for entries_by_image in errors.values()
                            for label, values in entries_by_image.items()
                            if not category or category == label
                        )
                        for (name, floor), (_, errors) in books.items()
                    },
                )
            )
    return rows, summary


def timing(run, seal):
    path = run / "B/times.csv"
    require(digest(path) == seal["files"]["B/times.csv"], "Timer digest")
    by_image = group(read(path), "image")
    require(list(by_image) == [(str(number),) for number in seal["ids"]], "Timer order")
    names = seal["names"]
    groups = defaultdict(list)
    for index, rows in enumerate(by_image.values()):
        shift = index % len(names)
        require(
            [row["name"] for row in rows] == names[shift:] + names[:shift], "Rotation"
        )
        previous = "first"
        for row in rows:
            groups[row["name"], previous].append(float(row["detector"]) * 1000)
            previous = row["name"]
    for (name, predecessor), values in sorted(groups.items()):
        yield dict(
            name=name,
            predecessor=predecessor,
            images=len(values),
            median_ms=np.median(values),
            p95_ms=np.percentile(values, 95),
        )


def exposure(tracks, seal):
    probes = PUBLIC / "probes.csv"
    require(digest(probes) == seal["files"]["B/probes.csv"], "Probe digest")
    index = group(read(probes), "image", "name", "block")
    people = group([row for row in tracks if row["iou"] == 0.5], "image")
    events = Counter(
        (int(row["image"]), row["variant"])
        for row in read(PUBLIC / "events.csv")
        if row["reference"] == "mask"
        and row["transition"] == "lost"
        and row["iou"] == "0.5"
    )
    for number in seal["ids"][:64]:
        eligible = people[number,]
        reference = [row for row in eligible if row["mask"] >= 0]
        for name in ("zero", "empty"):
            (probe,) = index[str(number), name, "12"]
            require(float(probe["active_delta"]) == 0, "Upstream change at first block")
            lost = events[number, name]
            if name == "empty":
                require(lost == sum(row["empty"] < 0 for row in reference), "D64 loss")
            yield dict(
                image=number,
                name=name,
                eligible=len(eligible),
                tp=len(reference),
                lost=lost,
                risk=lost / len(reference) if reference else None,
                **{
                    key: float(probe[key])
                    for key in ("wins", "peak_margin", "gate_delta", "feature_delta")
                },
            )


def association(rows, feature, control=None):
    centered = []
    for entries in group(rows, "eligible", "tp").values():
        if len(entries) < 2:
            continue
        values = np.array(
            [
                [row["risk"], row[feature], row[control] if control else 0]
                for row in entries
            ]
        )
        centered.extend(values - values.mean(0))
    outcome, measure, nuisance = np.array(centered).T
    if control:
        outcome -= nuisance * (nuisance @ outcome) / (nuisance @ nuisance)
        measure -= nuisance * (nuisance @ measure) / (nuisance @ nuisance)
    return len(centered), np.corrcoef(outcome, measure)[0, 1]


def risk_checks(exposures):
    rows = [row for row in exposures if row["name"] == "empty" and row["tp"] > 0]
    for feature, other in (("wins", "peak_margin"), ("peak_margin", "wins")):
        for control in (None, other):
            matched, coefficient = association(rows, feature, control)
            leave_one_out = [
                association(rows[:index] + rows[index + 1 :], feature, control)[1]
                for index in range(len(rows))
            ]
            yield dict(
                feature=feature,
                extra_control=control,
                eligible_images=len(rows),
                matched_images=matched,
                correlation=coefficient,
                omit_one_min=min(leave_one_out),
                omit_one_max=max(leave_one_out),
            )


def identity(row):
    return (
        int(row["image"]),
        int(row["category"]),
        int(row["annotation"]),
        float(row["iou"]),
    )


def swap_summary(tracks, losses, recovery):
    index = {identity(row): row for row in tracks}
    expected = {
        (key, floor)
        for key, row in index.items()
        for floor, suffix in ((0.15, ""), (0.001, "_low"))
        if row["mask" + suffix] >= 0 > row["empty" + suffix]
    }
    recoveries = {identity(row): row for row in recovery}
    require(len(recoveries) == len(recovery), "Duplicate recovery")
    groups = defaultdict(list)
    for row in losses:
        key = identity(row)
        floor = float(row["floor"])
        expected.remove((key, floor))
        track = index[key]
        location = int(row["location"])
        if floor == 0.15:
            recovered = recoveries.pop(key)
            require(
                int(recovered["recovered"]) == track["empty_low"]
                and int(recovered["original"]) == location,
                "Recovery GT",
            )
            cohort = (
                "persistent"
                if track["empty_low"] < 0
                else "same"
                if location == track["empty_low"]
                else "other"
            )
        else:
            cohort = "persistent" if track["mask"] >= 0 else "new"
        require(location == track["mask_low"], "Reference location")
        for name in ("all", cohort):
            groups[key[-1], floor, name].append(row)
    require(not expected and not recoveries, "Incomplete replay")
    for (iou, floor, cohort), rows in sorted(groups.items()):
        stages = Counter(row["stage"] for row in rows)
        yield dict(
            iou=iou,
            floor=floor,
            cohort=cohort,
            losses=len(rows),
            **{
                "stage_" + key: stages[key]
                for key in (
                    "class",
                    "cutoff",
                    "nms",
                    "clip",
                    "cap",
                    "localization",
                    "competition",
                )
            },
            below=sum(float(row["empty_score"]) < floor for row in rows),
            correct_below_good_box=sum(
                row["stage"] == "cutoff" and float(row["empty_iou"] or 0) >= iou
                for row in rows
            ),
            poor_iou=sum(
                not row["empty_iou"] or float(row["empty_iou"]) < iou for row in rows
            ),
            **{
                prefix + name: sum(
                    (int(row["loc_" + (inverse(code) if restore else code)]) >= 0)
                    == restore
                    for row in rows
                )
                for prefix, restore in (("lose_", False), ("restore_", True))
                for name, code in zip(FACTORS, SWAPS, strict=True)
            },
            restore_bypass=sum(int(row["loc_bypass"]) >= 0 for row in rows),
            score_both_directions=sum(
                int(row["loc_10100"]) < 0 <= int(row["loc_01011"]) for row in rows
            ),
        )


def publish(run, replay, output):
    require(not output.resolve().is_relative_to(run.resolve()), "Private run tree")
    evidence = json.loads((PUBLIC / "evidence.json").read_text())
    require(digest(run / "B.json") == evidence["B"]["seal"], "Collection")
    seal = json.loads((run / "B.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    tracks, summary = transitions(run)
    table(output / "tracks.csv", tracks)
    table(output / "flows.csv", summary)
    table(output / "timing.csv", timing(run, seal))
    exposures = list(exposure(tracks, seal))
    table(output / "exposure.csv", exposures)
    table(output / "risk.csv", risk_checks(exposures))
    losses, recovery = [read(replay / name) for name in ("losses.csv", "recovery.csv")]
    table(output / "swaps.csv", swap_summary(tracks, losses, recovery))
    for name in ("losses.csv", "recovery.csv", "width.csv"):
        shutil.copyfile(replay / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.run, args.replay, args.output)
