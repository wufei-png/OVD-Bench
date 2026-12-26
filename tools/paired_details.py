"""Derive same-class suppression exchanges and D64 runner-up diagnostics."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from paired import SETTINGS, assignment, contrasts, require, shards, table
from paired_audit import read
from val_score import suppress
from val_trace import overlap, padded, raw_at


def gaps(run, items):
    for setting in SETTINGS.values():
        if setting.active == 1:
            continue
        for index, item in enumerate(items[:64]):
            raw = raw_at(run, setting, index)
            scores = raw[4:]
            locations = np.arange(scores.shape[1])
            best = scores.argmax(0)
            top = scores[best, locations].copy()
            scores[best, locations] = -1
            second = scores.argmax(0)
            margin = top - scores[second, locations]
            chosen = top >= np.float32(0.15)
            closest = (
                int(np.argmin(np.where(chosen, margin, np.inf)))
                if chosen.any()
                else int(margin.argmin())
            )
            yield dict(
                setting=setting.name,
                image=item["id"],
                locations=len(top),
                ties=int(np.sum(margin == 0)),
                median_gap=np.median(margin),
                candidates=chosen.sum(),
                selected_ties=int(np.sum(chosen & (margin == 0))),
                closest=closest,
                first=best[closest],
                runner=second[closest],
                score=top[closest],
                gap=margin[closest],
            )


def records(run, items, setting):
    for start, block in shards(items):
        with np.load(
            run / setting.group / str(start) / (setting.case + ".npz")
        ) as source:
            rows, offsets, kept, ends = (
                source[key] for key in ("rows", "offsets", "kept", "ends")
            )
            require(
                source["ids"].tolist() == [item["id"] for item in block], setting.name
            )
        for index in range(len(block)):
            yield (
                rows[offsets[index] : offsets[index + 1]],
                kept[ends[index] : ends[index + 1]],
            )


def ids(rows):
    return {(int(row[0]), int(row[1])) for row in rows}


def parent_map(rows):
    _, parents = suppress(rows)
    return {
        int(rows[index, 0]): int(rows[parent, 0])
        for index, parent in enumerate(parents)
        if parent >= 0
    }


def suppressors(run, items):
    events = defaultdict(list)
    for event in read(run / "traces.csv"):
        if event["suppressor0"] or event["suppressor1"]:
            events[event["reference"], event["variant"], int(event["index"])].append(
                event
            )
    for left, right in contrasts():
        for index, views in enumerate(
            zip(records(run, items, left), records(run, items, right), strict=True)
        ):
            for event in events.pop((left.name, right.name, index), []):
                side = int(bool(event["suppressor1"]))
                rows = [
                    view[0][view[0][:, 2] >= np.float32(event["cutoff"])]
                    for view in views
                ]
                parents = [parent_map(group) for group in rows]
                candidates = [{int(row[0]): row for row in group} for group in rows]
                location = int(event["location"])
                seen = set()
                while location in parents[side] and (side, location) not in seen:
                    seen.add((side, location))
                    winner = parents[side][location]
                    if len(seen) == 1:
                        require(str(winner) == event[f"suppressor{side}"], event)
                    current = candidates[side][winner]
                    other = candidates[1 - side].get(winner)
                    state = (
                        "below"
                        if other is None
                        else "class"
                        if other[1] != current[1]
                        else "suppressed"
                        if winner in parents[1 - side]
                        else "kept"
                    )
                    yield dict(
                        **{
                            key: event[key]
                            for key in (
                                "reference",
                                "variant",
                                "image",
                                "annotation",
                                "cutoff",
                                "iou",
                                "transition",
                            )
                        },
                        depth=len(seen),
                        side=side,
                        location=location,
                        suppressor=winner,
                        score=current[2],
                        other_score=other[2] if other is not None else None,
                        other_state=state,
                    )
                    if state != "suppressed" or winner == int(event["location"]):
                        break
                    location, side = winner, 1 - side
    require(not events, "Unvisited suppressors")


def exchanges(first, second):
    rows, final = first
    other, after = second
    shared = ids(rows) & ids(other)
    removed = (ids(final) - ids(after)) & shared
    added = (ids(after) - ids(final)) & shared
    if not removed or not added:
        return []
    old = parent_map(rows)
    new = parent_map(other)
    before = {int(row[0]): row for row in rows}
    variant = {int(row[0]): row for row in other}
    pairs = []
    for location, label in sorted(removed):
        winner = new.get(location)
        if (winner, label) not in added or old.get(winner) != location:
            continue
        delta = before[location][2] - before[winner][2]
        changed = variant[location][2] - variant[winner][2]
        require(delta >= 0 and changed <= 0, "Rank direction")
        pairs.append(
            dict(
                label=label,
                removed=location,
                added=winner,
                margin0=delta,
                margin1=changed,
                tied=int(delta == 0 or changed == 0),
                iou=overlap(padded(before[location][3:]), padded(variant[winner][3:])),
            )
        )
    return pairs


def details(run, items):
    examples = []
    for left, right in contrasts():
        totals = Counter()
        for item, first, second in zip(
            items, records(run, items, left), records(run, items, right), strict=True
        ):
            pairs = exchanges(first, second)
            totals["images"] += bool(pairs)
            totals["pairs"] += len(pairs)
            totals["tied_images"] += any(pair["tied"] for pair in pairs)
            for pair in pairs:
                totals["tied_pairs"] += pair["tied"]
                if pair["tied"] and totals["tied_pairs"] <= 3:
                    examples.append(
                        dict(
                            reference=left.name,
                            variant=right.name,
                            image=item["id"],
                            **pair,
                        )
                    )
        yield dict(
            reference=left.name,
            variant=right.name,
            **{
                name: totals[name]
                for name in ("images", "pairs", "tied_images", "tied_pairs")
            },
        )
    if examples:
        table(run / "exchange_examples.csv", examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    items = assignment(args.run)
    table(args.run / "exchanges.csv", details(args.run, items))
    table(args.run / "gaps.csv", gaps(args.run, items))
    table(args.run / "suppressors.csv", suppressors(args.run, items))
