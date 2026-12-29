"""Validate the adaptive schedule and replay detection and VOC decisions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from boundary_transfer import DIRECTIONS, GRID, refine, unpack
from boundary_voc import decode
from paired import digest, hashed, require


def table(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coords(first):
    if not first:
        return []
    bits = np.unpackbits(unpack(first["bits"], np.uint8))[: np.prod(first["shape"])]
    return [
        [first["block"], *j] for j in np.argwhere(bits.reshape(first["shape"])).tolist()
    ]


def event(old, new):
    require(old.keys() == new.keys(), "GT")
    return [f"{key}:{a}>{new[key]}" for key, a in old.items() if a != new[key]]


def comparison(a, b):
    result = {
        k: int(a[k] != b[k]) for k in ("rank", "parent", "kept", "records", "restored")
    }
    for label, (old, fp), (new, other) in zip(
        ("50", "75"), a["matches"], b["matches"], strict=True
    ):
        changes = event(old, new)
        result.update(
            {
                "tp" + label: sum(i >= 0 for i in old.values()),
                "fp" + label: other - fp,
                "loss" + label: sum(i >= 0 and new[k] < 0 for k, i in old.items()),
                "gain" + label: sum(i < 0 and new[k] >= 0 for k, i in old.items()),
                "switch" + label: sum(
                    i >= 0 and new[k] >= 0 and i != new[k] for k, i in old.items()
                ),
                "exact" + label: sum(
                    i >= 0 and i == new[k] and a["records"][i] == b["records"][i]
                    for k, i in old.items()
                ),
                "events" + label: "|".join(changes),
            }
        )
    return result


def surfaces(plan, rows, origin):
    fixed = [r for r in rows if r["kind"] == "fixed"]
    require([r["t"] for r in fixed] == list(GRID), "grid")
    mids = [r for r in rows if r["kind"] == "mid"]
    iterator = iter(mids)
    expected = refine(
        [bool(origin["first"])] + [bool(r["first"]) for r in fixed],
        lambda t: bool(next(iterator)["first"]),
    )
    require(expected == [r["t"] for r in mids], "bisection mismatch")
    allrows = [origin, *rows]
    steady = [r["t"] for r in allrows if not r["first"]]
    changed = [r["t"] for r in allrows if r["first"]]
    status = "resolved"
    if origin["first"]:
        status = "origin"
    elif not changed:
        status = "censored"
    elif max(steady) >= min(changed):
        status = "reversal"
    elif not mids:
        status = "no_grid_crossing"
    best = plan["t"]
    sites = plan["sites"]
    blocks = {s[0] for s in plan["near"]}
    result = dict(
        status=status,
        estimate=best,
        sites=json.dumps(sites, separators=(",", ":")),
        tied=int(len(sites) > 1),
        near=len(plan["near"]),
        second=plan["second"],
        predicted=next(iter(blocks)) if len(blocks) == 1 else 0,
        low=None,
        high=None,
        width=None,
        lower=None,
        upper=None,
        block=None,
        count=None,
        location=None,
        correct=None,
        unique=None,
        overlap=None,
        same_set=None,
        fixed_site=None,
        side=None,
    )
    sides = [r for r in rows if r["kind"] in ("low", "high")]
    if sides:
        result["side"] = int(not sides[0]["first"] and bool(sides[1]["first"]))
    if status != "resolved":
        return result
    series = [origin, *fixed, *mids]
    low = max(r["t"] for r in series if not r["first"])
    top = min((r for r in series if r["first"]), key=lambda r: r["t"])
    high = top["t"]
    observed = coords(top["first"])
    require(0 < high - low <= 0.45 / 4096 + 1e-14 and observed, "bracket")
    valid = best is not None and 0 <= best <= 1
    actual = top["first"]["block"]
    result.update(
        low=low,
        high=high,
        width=high - low,
        lower=max(0, low - best, best - high) if valid else 1.0,
        upper=max(abs(low - best), abs(high - best)) if valid else 1.0,
        block=actual,
        count=len(observed),
        location=json.dumps(observed, separators=(",", ":")),
        correct=int(result["predicted"] == actual),
        unique=int(len(plan["near"]) == 1 and sites == observed),
        overlap=int(any(s in observed for s in sites)),
        same_set=int(sites == observed),
        fixed_site=int(observed == [[21, 1, 35, 1]]),
    )
    return result


def observation(item, ref, baseline, ordinary, row, pred):
    indices = unpack(row["indices"], np.int32)
    planes = unpack(row["planes"], np.float32).reshape(10, -1)
    require(
        len(indices) == planes.shape[1] and np.all(np.diff(indices) > 0), "locations"
    )
    require(
        np.array_equal(
            np.flatnonzero(baseline[4:].max(0) >= np.float32(0.15)),
            indices[baseline[4:, indices].max(0) >= np.float32(0.15)],
        ),
        "union",
    )
    observed = decode(planes, indices, item)
    changes = comparison(ordinary, observed)
    events = {}
    if changes["events50"] or changes["events75"]:
        for key, hybrid in (
            ("score", np.vstack((baseline[:4, indices], planes[4:]))),
            ("box", np.vstack((planes[:4], baseline[4:, indices]))),
        ):
            delta = comparison(ordinary, decode(hybrid, indices, item))
            for suffix in ("50", "75"):
                events[key + suffix] = delta["events" + suffix]
    layers = row["layers"]
    first = row["first"]
    block = first["block"] if first else 0
    plan = ref["plans"].get(row["direction"])
    estimate = plan["t"] if plan else None
    expected = pred["first"] if pred else None
    return dict(
        image=item["id"],
        model=ref["model"],
        direction=row["direction"],
        kind=row["kind"],
        t=row["t"],
        duplicate=int(row.get("duplicate", False)),
        estimate=estimate,
        predicted=int(estimate is not None and row["t"] > estimate),
        block=block,
        pred_block=(expected["block"] if expected else 0) if pred else None,
        sites_equal=int(first == expected) if pred else None,
        gt=len(ordinary["matches"][0][0]),
        margin=ref["margin"],
        risk=pred["risk"] if pred else None,
        wins=pred["wins"] if pred else None,
        excess=pred["excess"] if pred else None,
        direct="|".join(str(layer["wins"]) for layer in layers),
        ties="|".join(str(layer["ties"]) for layer in layers),
        local="|".join(str(layer["excess"]) for layer in layers),
        **{
            key: "|".join(
                str(b) for b, r in zip((12, 15, 18, 21), layers) if key in r["changed"]
            )
            for key in ("incoming", "active", "maximum", "gate", "feature")
        },
        **{
            name: max(layer["shift"][i] for layer in layers)
            for i, name in enumerate(("dmax", "dgate", "dfeature"))
        },
        **{
            name: int(row[name] != ref[name])
            for name in ("scores", "boxes", "winners", "members")
        },
        **changes,
        **{k: events.get(k, "") for k in ("score50", "score75", "box50", "box75")},
    )


def replay(folder, run, out):
    out.mkdir()
    items = json.loads((folder / "voc.json").read_text())["images"]
    require(digest(run / "mask.jsonl") == (run / "seal").read_text().strip(), "seal")
    refs = iter(map(json.loads, (run / "mask.jsonl").open()))
    stream = iter(map(json.loads, (run / "admit.jsonl").open()))
    row = next(stream)
    summary = []
    observations = []
    times = []
    for item in items:
        for key in ("s", "m"):
            ref = next(refs)
            require((ref["image"], ref["model"]) == (item["id"], key), "order")
            baseline = unpack(ref["planes"], np.float32).reshape(10, 33600)
            require(
                hashed(baseline[:4]) == ref["boxes"]
                and hashed(baseline[4:]) == ref["scores"],
                "hash",
            )
            ordinary = decode(baseline, np.arange(33600), item)
            times.append([key, "mask", *ref["seconds"]])
            series = []
            seen = {}
            while row and (row["image"], row["model"]) == (item["id"], key):
                if row.get("duplicate"):
                    row = {**seen[row["text"]], **row}
                else:
                    times.append([key, row["kind"], *row["seconds"]])
                    seen[row["text"]] = row
                series.append(row)
                row = next(stream, None)
            require([r["kind"] for r in series[:2]] == ["repeat", "mean"], "controls")
            for control in series[:2]:
                observations.append(
                    observation(item, ref, baseline, ordinary, control, None)
                )
            for name in DIRECTIONS:
                seq = [r for r in series if r["direction"] == name]
                plan = ref["plans"][name]
                summary.append(
                    dict(
                        image=item["id"],
                        model=key,
                        direction=name,
                        **surfaces(plan, seq, series[1]),
                    )
                )
                for i, entry in enumerate(seq):
                    pred = plan["points"][i] if i < len(plan["points"]) else None
                    require(
                        entry["kind"] == "mid"
                        if pred is None
                        else pred["t"] == entry["t"],
                        "test point",
                    )
                    observations.append(
                        observation(item, ref, baseline, ordinary, entry, pred)
                    )
    require(
        row is None and next(refs, None) is None and len(summary) == 1024, "coverage"
    )
    table(out / "brackets.csv", summary)
    table(out / "decisions.csv", observations)
    for key in ("s", "m"):
        for kind in ("mask", "repeat", "mean", "fixed", "mid", "low", "high"):
            values = np.array([r[2:] for r in times if r[:2] == [key, kind]])
            print(key, kind, len(values), values.sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "run", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    replay(args.folder, args.run, args.out)
