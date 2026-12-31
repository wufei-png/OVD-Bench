"""Offline reach of person competition at fixed fusion, before and after NMS."""

import argparse
import json
from pathlib import Path

import numpy as np

from boundary_voc import match
from expansion import FLOOR, IOUS, evaluate
from expansion_collect import inputs
from expansion_report import old_records
from paired import digest, hashed, require, table


def survivors(cell):
    return {
        int(np.frombuffer(bytes.fromhex(s), np.float32)[0]) for s in old_records(cell)
    }


def disposition(cell, targets, loc, category, key):
    """Recover the matching outcome at this row's turn in stable score order."""
    rows = [r for r in cell["restored"] if r["category_id"] == category]
    index = next((i for i, r in enumerate(rows) if r["location"] == loc), None)
    if index is None:
        return "clipped"
    if index >= 100:
        return "capped"
    if loc in cell["old"][key]["hits"].values():
        return "hit"
    _, previous = match(rows[:index], targets, IOUS[key])
    _, current = match(rows[: index + 1], targets, IOUS[key])
    return "fp" if current > previous else "ignored"


def reach(planes, before, after, targets):
    """Both cells use the same dense planes. Only the first argmax domain changes."""
    best = planes[4:10].max(axis=0)
    eligible = best >= FLOOR
    accepted = set(np.flatnonzero(eligible).tolist())
    stolen = set(np.flatnonzero(eligible & (planes[10] > best)).tolist())
    require(accepted == set(before["rank"]), "candidate mismatch")
    winners = planes[4:].argmax(axis=0)
    retained = {loc for loc in after["rank"] if winners[loc] < 6}
    require(retained == accepted - stolen, "argmax mismatch")

    left, right = survivors(before), survivors(after)
    direct = left & stolen
    blocked = left - right - stolen
    released = right - left
    require(left <= accepted and right <= retained, "NMS domain")
    # A newly suppressed old row must have a newly released old suppressor.
    for loc in blocked:
        require(after["parent"][str(loc)] in released, "indirect suppression")
    for loc in released:
        require(before["parent"][str(loc)] in left - right, "release")
    parent_changes = sum(
        before["parent"].get(str(loc)) != after["parent"].get(str(loc))
        for loc in retained
    )
    result = dict(
        candidates=len(accepted),
        ties=int(np.count_nonzero(eligible & (planes[10] == best))),
        stolen=len(stolen),
        kept=len(left),
        stolen_kept=len(direct),
        released=len(released),
        blocked=len(blocked),
        parent_changes=parent_changes,
        remaining_kept=len(right),
    )
    events = []
    for loc in sorted(stolen):
        category = int(planes[4:10, loc].argmax()) + 1
        outcomes = (
            [disposition(before, targets, loc, category, key) for key in IOUS]
            if loc in direct
            else ["suppressed"]
        )
        events.append(":".join([str(loc), str(category), *outcomes]))
    result["events"] = "|".join(events)
    for key in IOUS:
        hits = before["old"][key]["hits"]
        other = after["old"][key]["hits"]
        matched = {loc for loc in hits.values() if loc >= 0}
        lost = {loc for g, loc in hits.items() if loc >= 0 > other[g]}
        switches = {
            loc
            for g, loc in hits.items()
            if other[g] >= 0 and loc >= 0 and loc != other[g]
        }
        require(
            matched <= left and (matched - right) <= lost | switches, "hit identity"
        )
        counts = dict(
            hits=len(matched),
            stolen_hits=len(matched & direct),
            blocked_hits=len(matched & blocked),
            lost=len(lost),
            direct_loss=len(lost & direct),
            blocked_loss=len(lost & blocked),
            rematched_loss=len(lost & right),
            switched=len(switches),
            gained=sum(loc < 0 <= other[g] for g, loc in hits.items()),
        )
        result.update({name + "_" + key: value for name, value in counts.items()})
    return result


def analyze(folder, run, out):
    evidence = json.loads((run / "evidence.json").read_text())
    items = inputs(folder, evidence["cpu"])
    require(evidence["inputs"] == digest(folder / "inputs.json"), "input identity")
    results = []
    for fusion, name in enumerate(("forecast.jsonl", "observed.jsonl")):
        path = run / name
        require(digest(path) == evidence[name], name)
        with path.open() as source:
            for item, record in zip(items, map(json.loads, source), strict=True):
                image = item["id"]
                planes = np.load(run / f"{fusion}-{image}.npy")
                require(
                    image == record["image"] and hashed(planes) == record["planes"],
                    "dense identity",
                )
                pair = evaluate(planes, item, fusion)["cells"]
                require(pair == record["cells"], "replay discrepancy")
                counts = reach(
                    planes, pair[f"{fusion}0"], pair[f"{fusion}1"], item["gt"]
                )
                results.append(dict(image=image, fusion=fusion, **counts))
    table(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "run", "out"):
        parser.add_argument(key, type=Path)
    analyze(**vars(parser.parse_args()))
