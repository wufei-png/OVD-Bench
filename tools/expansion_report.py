"""Replay sealed dense outputs, cross-check assignment and report paired uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np

from boundary_replay import coords
from boundary_transfer import write
from boundary_verify import check
from expansion import CELLS, FLOOR, IOUS, decode, evaluate
from expansion_collect import feed, inputs, verify_seal
from expansion_inputs import support
from expansion_stats import blocks, counts, interval, summarize, weights
from paired import digest, hashed, require, table, write_json


def verify_decoder(planes, item, competition):
    # Class-aware suppression and per-class caps allow independent COCOeval checks.
    # Split *after* argmax. Map person alone to category 1 in the six-slot checker.
    scores = planes[4 : 10 + competition]
    winner = np.argmax(scores, axis=0)
    for new in (False, True):
        indices = np.flatnonzero((winner == 6) == new)
        rows = planes[:, indices]
        subset = np.vstack((rows[:4], rows[10:11])) if new else rows[:10]
        gt = [
            dict(g, category=1 if new else g["category"])
            for g in item["gt"]
            if (g["category"] == 7) == new
        ]
        check(subset, indices, dict(item, gt=gt))


def replay(run, item, record, fusion, bank):
    name = item["id"]
    planes = np.load(run / f"{fusion}-{name}.npy")
    expected = feed(None, bank, fusion)
    require(
        record["image"] == name
        and record["planes"] == hashed(planes)
        and record["text"] == hashed(expected["text"])
        and record["mask"] == hashed(expected["keep"]),
        "feed or archive",
    )
    if not fusion:
        require(record["control"] == hashed(planes[:10]), "control")
    for key, value in evaluate(planes, item, fusion).items():
        require(value == record[key], ("replay", name, fusion, key))
    for competition in (0, 1):
        verify_decoder(planes, item, competition)
    return planes


def trace(planes, cell, loc, key):
    scores = planes[4:, loc]
    rank = cell["rank"]
    return dict(
        winner=int(scores.argmax()) + 1,
        score=float(scores.max()),
        person_score=float(scores[6]),
        passes=bool(scores.max() >= FLOOR),
        assigned=next(
            (g for g, v in cell["old"][key]["hits"].items() if v == loc), None
        ),
        rank=rank.index(loc) if loc in rank else None,
        suppressor=cell["parent"].get(str(loc)),
        box=planes[:4, loc].tolist(),
        restored=next(
            (p["bbox"] for p in cell["restored"] if p["location"] == loc), None
        ),
    )


def discordance(item, key, planes, cells, g):
    match = {c: cells[c]["old"][key]["hits"][g] for c in CELLS}
    locations = sorted(set(match.values()) - {-1})
    target = next(t for t in item["gt"] if t["id"] == int(g))
    result = dict(
        image=item["id"],
        iou=key,
        gt=int(g),
        category=target["category"],
        target=target["box"],
        matched=match,
    )
    for i, c in enumerate(("01", "11")):
        result[c] = {
            str(loc): trace(planes[i], cells[c], loc, key) for loc in locations
        }
    for label, box, score in (("scores_only", 0, 1), ("boxes_only", 1, 0)):
        hybrid = np.vstack((planes[box][:4], planes[score][4:]))
        result[label] = decode(hybrid, item, 1)["old"][key]["hits"][g]
    # Transfer only the queried class score at the retained side's match.
    loc = max(match["01"], match["11"])
    channel = 3 + target["category"]
    for i, c in enumerate(("01", "11")):
        hybrid = planes[i].copy()
        hybrid[channel, loc] = planes[1 - i][channel, loc]
        result[c + "_swap_one_score"] = decode(hybrid, item, 1)["old"][key]["hits"][g]
    return result


def endpoint(ref, obs, sites):
    def block(record):
        return record["first"]["block"] if record["first"] else 0

    plan, actual = ref["first"], obs["first"]
    if plan != actual:
        left, right = [set(map(tuple, coords(first))) for first in (plan, actual)]
        for side, difference in (
            ("forecast", left - right),
            ("observed", right - left),
        ):
            for spot in sorted(difference):
                write(sites, dict(image=ref["image"], only=side, site=spot))
    return dict(
        image=ref["image"],
        predicted=block(ref),
        actual=block(obs),
        exact=int(plan == actual),
        ray_t=ref["ray"]["t"],
        minimizers=json.dumps(ref["ray"]["sites"]),
        forecast_ties=sum(x["ties"] for x in ref["layers"]),
        observed_ties=sum(x["ties"] for x in obs["layers"]),
    )


def old_records(cell):
    return [
        s for s in cell["kept"] if np.frombuffer(bytes.fromhex(s), np.float32)[1] < 6
    ]


def summary(rows, endpoints, out):
    draws = weights(len(endpoints))
    pairs = [(r["predicted"], r["actual"]) for r in endpoints]
    block = blocks(pairs, draws)
    block["exact_set"] = interval(
        draws @ np.array([r["exact"] for r in endpoints]) / len(endpoints)
    )
    write_json(out / "blocks.json", block)
    stats = []
    for key in IOUS:
        subset = [r for r in rows if r["iou"] == key]
        require(
            [r["image"] for r in subset] == [r["image"] for r in endpoints],
            "paired order",
        )
        strata = {"all": list(range(len(subset)))}
        for i, row in enumerate(subset):
            for group in (
                "new_" + row["new"],
                "old_" + row["old"] + "_new_" + row["new"],
            ):
                strata.setdefault(group, []).append(i)
        for group, indices in strata.items():
            values = [subset[i]["counts"] for i in indices]
            for name, result in summarize(values, draws[:, indices]).items():
                stats.append(dict(iou=key, stratum=group, metric=name, **result))
    table(out / "metrics.csv", stats)


def report(folder, run, out):
    evidence = json.loads((run / "evidence.json").read_text())
    items = inputs(folder, evidence["cpu"])
    require(evidence["inputs"] == digest(folder / "inputs.json"), "inputs")
    for name in ("forecast.jsonl", "observed.jsonl"):
        require(evidence[name] == digest(run / name), name)
    seal = (run / "seal").read_text().strip()
    require(seal == evidence["forecast.jsonl"], "seal")
    verify_seal(run, seal, evidence["cpu"])
    bank = np.load(folder / "bank.npy")
    rows, endpoints = [], []
    out.mkdir()
    with (
        (run / "forecast.jsonl").open() as before,
        (run / "observed.jsonl").open() as after,
        (out / "sites.jsonl").open("x") as sites,
        (out / "errors.jsonl").open("x") as errors,
        (out / "gt.jsonl").open("x") as gt,
    ):
        for item, ref, obs in zip(
            items, map(json.loads, before), map(json.loads, after), strict=True
        ):
            planes = [
                replay(run, item, record, f, bank)
                for f, record in enumerate((ref, obs))
            ]
            endpoints.append(endpoint(ref, obs, sites))
            cells = {**ref["cells"], **obs["cells"]}
            strata = support(item)
            baseline = old_records(cells["00"])
            changed = {
                f"old_records_changed_{c}": int(old_records(cells[c]) != baseline)
                for c in CELLS[1:]
            }
            for key in IOUS:
                data = counts(cells, ref["forecast"], key)
                rows.append(
                    dict(
                        image=item["id"],
                        iou=key,
                        old=strata["old"],
                        new=strata["new"],
                        counts={**data, **changed},
                    )
                )
                for g, prediction in ref["forecast"][key].items():
                    locs = {c: cells[c]["old"][key]["hits"][g] for c in CELLS}
                    actual = int(locs["11"] < 0)
                    write(
                        gt,
                        dict(
                            image=item["id"],
                            iou=key,
                            gt=int(g),
                            prediction=prediction,
                            actual=actual,
                            locations=locs,
                        ),
                    )
                    if actual != prediction:
                        write(errors, discordance(item, key, planes, cells, g))
    table(out / "endpoints.csv", endpoints)
    write_json(out / "images.json", rows)
    summary(rows, endpoints, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "run", "out"):
        parser.add_argument(key, type=Path)
    report(**vars(parser.parse_args()))
