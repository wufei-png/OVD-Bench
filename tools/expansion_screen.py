"""Developer-only three-word shared-mask screening, with a gated admitted pass."""

import argparse
import csv
import json
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort

from boundary_inputs import PREFIX, fingerprints
from boundary_transfer import profile, session, telemetry, write
from expansion import FLOOR, evaluate
from expansion_collect import call, feed
from expansion_design_sample import OLD, NEW
from expansion_inputs import ARCHIVE, PUBLIC, status
from expansion_report import verify_decoder
from paired import ROOT, digest, hashed, require, write_json
from verify import preprocess
from vocabulary import COCO

WORDS = ("motorcycle", "train", "sheep")
GATE = 35


def prepare(archive, stage, world, out):
    identity = json.loads((ROOT / "results/paired/identity.json").read_text())
    require(
        digest(archive) == ARCHIVE
        and digest(world) == identity["artifacts"]["world.npy"],
        "source",
    )
    pinned = json.loads((PUBLIC / "inputs.json").read_text())
    out.mkdir()
    for name in ("s.onnx", "control.npy"):
        require(digest(stage / name) == pinned[name], name)
        shutil.copyfile(stage / name, out / name)
    bank = np.load(world)[0, [COCO.index(w) for w in OLD + WORDS]]
    control = np.load(out / "control.npy")
    require(
        bank.dtype == np.float32
        and bank.shape == (9, 512)
        and hashed(bank[:6]) == hashed(control[:6]),
        "bank",
    )
    np.save(out / "bank.npy", bank)
    mapping = [
        dict(xml=v, text=w, index=COCO.index(w), row_hash=hashed(row))
        for v, w, row in zip(OLD + NEW, OLD + WORDS, bank, strict=True)
    ]
    with (PUBLIC / "next_dev.csv").open() as stream:
        sample = list(csv.DictReader(stream))
    items = []
    with ZipFile(archive) as voc:
        for record in sample:
            name = record["image"]
            data = voc.read(PREFIX + f"JPEGImages/{name}.jpg")
            jpg, rgb, (width, height) = fingerprints(data)
            require((jpg, rgb) == (record["jpeg"], record["rgb"]), name)
            xml = voc.read(PREFIX + f"Annotations/{name}.xml")
            root = ET.fromstring(xml)
            require(
                root.findtext("filename") == name + ".jpg"
                and (width, height)
                == tuple(int(root.findtext("size/" + k)) for k in ("width", "height")),
                name,
            )
            gt = []
            for i, obj in enumerate(root.findall("object")):
                word = obj.findtext("name")
                if word not in OLD + NEW:
                    continue
                difficult = int(obj.findtext("difficult"))
                x, y, r, b = [
                    int(obj.findtext("bndbox/" + k))
                    for k in ("xmin", "ymin", "xmax", "ymax")
                ]
                require(
                    difficult in (0, 1)
                    and 1 <= x <= r <= width
                    and 1 <= y <= b <= height,
                    name,
                )
                gt.append(
                    dict(
                        id=i + 1,
                        category=(OLD + NEW).index(word) + 1,
                        box=[x - 1, y - 1, r, b],
                        difficult=difficult,
                    )
                )
            for c, word in enumerate(OLD + NEW, 1):
                require(
                    int(record[word])
                    == dict(absent=-1, difficult_only=0, eligible=1)[
                        status([g for g in gt if g["category"] == c])
                    ],
                    (name, word),
                )
            path = out / (name + ".jpg")
            path.write_bytes(data)
            items.append(
                dict(
                    id=name,
                    width=width,
                    height=height,
                    jpeg=jpg,
                    rgb=rgb,
                    xml=hashed(xml),
                    tensor=hashed(preprocess(path)),
                    gt=gt,
                )
            )
    require(len(items) == 512 and len({i["id"] for i in items}) == 512, "sample")
    write_json(out / "dev.json", dict(mapping=mapping, images=items))
    write_json(
        out / "inputs.json",
        {k: digest(out / k) for k in ("dev.json", "s.onnx", "bank.npy", "control.npy")},
    )


def word_item(item, index):
    return dict(
        item,
        gt=[
            dict(g, category=min(g["category"], 7))
            for g in item["gt"]
            if g["category"] <= 6 or g["category"] == 7 + index
        ],
    )


def measures(planes, cells):
    before, after = cells
    h0, h1 = [c["old"]["50"]["hits"] for c in cells]
    top = planes[4:10].max(0)
    label = planes[4:10].argmax(0)
    stolen = set(np.flatnonzero((planes[10] > top) & (top >= FLOOR)).tolist())
    kept = [
        int(row[0])
        for s in before["kept"]
        if (row := np.frombuffer(bytes.fromhex(s), np.float32))[1] < 6
    ]
    first = {}
    for loc in kept:
        if loc in stolen:
            first.setdefault(int(label[loc]), kept.index(loc))
    hits = [loc for loc in h0.values() if loc >= 0]
    exposed = {
        g
        for g, loc in h0.items()
        if loc >= 0
        and int(label[loc]) in first
        and kept.index(loc) >= first[int(label[loc])]
    }
    direct = {g for g, loc in h0.items() if loc >= 0 and loc in stolen}
    lost = {g for g, loc in h0.items() if loc >= 0 and h1[g] < 0}
    replaced = {g for g in direct if h1[g] >= 0}
    require(lost <= exposed and direct <= exposed, "prefix exposure")
    return dict(
        N=len(hits),
        E=sorted(exposed),
        direct=sorted(direct),
        replaced=sorted(replaced),
        indirect=sorted(lost - direct),
        P=sorted(lost),
    )


def totals(rows):
    return {
        word: {
            k: dict(
                images=sum(bool(r["metrics"][k]) for r in rows if r["word"] == word),
                gt=sum(len(r["metrics"][k]) for r in rows if r["word"] == word),
            )
            for k in ("E", "direct", "replaced", "indirect", "P")
        }
        for word in WORDS
    }


def choose(summary):
    word = max(
        WORDS,
        key=lambda w: (
            summary[w]["P"]["images"],
            summary[w]["E"]["images"],
            -WORDS.index(w),
        ),
    )
    return word if summary[word]["P"]["images"] >= GATE else None


def load_inputs(folder):
    pinned = PUBLIC / "screen_inputs.json"
    require(digest(folder / "inputs.json") == digest(pinned), "manifest")
    for k, v in json.loads(pinned.read_text()).items():
        require(digest(folder / k) == v, k)
    manifest = json.loads((folder / "dev.json").read_text())
    require(
        digest("val_nms.so")
        == json.loads((ROOT / "results/paired/identity.json").read_text())["decoder"],
        "decoder",
    )
    return (
        manifest["images"],
        np.load(folder / "bank.npy"),
        np.load(folder / "control.npy"),
    )


def checked(planes, item, f):
    cells = evaluate(planes, item, f)["cells"]
    for c in (0, 1):
        verify_decoder(planes, item, c)
    return cells


def collect(folder, out):
    start = time.monotonic()
    out.mkdir()
    items, bank, control = load_inputs(folder)
    require(ort.__version__ == "1.20.2", "ORT")
    print("device", telemetry(), flush=True)
    net = session(folder / "s.onnx", out, False)
    rows = []
    calls = 0

    def infer(image, text, f):
        nonlocal calls
        require(calls < 3072 and time.monotonic() - start < 1630, "budget")
        (raw,), seconds = call(net, feed(image, text, f))
        calls += 1
        return raw[0, :11].copy(), seconds

    def load(item):
        path = folder / (item["id"] + ".jpg")
        image = np.ascontiguousarray(preprocess(path))
        require(
            digest(path) == item["jpeg"] and hashed(image) == item["tensor"], "image"
        )
        return image

    def save(name, planes):
        np.save(out / name, planes)
        return hashed(planes)

    placement = None
    with (out / "forecast.jsonl").open("x") as stream:
        for i, item in enumerate(items):
            image = load(item)
            name = item["id"]
            base, _ = infer(image, control, 0)
            if i == 0:
                placement = profile(net, False)
                print("placement", placement, flush=True)
            save("control-" + name + ".npy", base[:10])
            for j, word in enumerate(WORDS):
                planes, seconds = infer(image, bank[[0, 1, 2, 3, 4, 5, 6 + j]], 0)
                require(
                    planes[:10].tobytes() == base[:10].tobytes(),
                    ("old parity", name, word),
                )
                cells = checked(planes, word_item(item, j), 0)
                row = dict(
                    image=name,
                    word=word,
                    control=hashed(base[:10]),
                    planes=save(word + "-" + name + ".npy", planes),
                    seconds=seconds,
                    cells=cells,
                    metrics=measures(planes, [cells["00"], cells["01"]]),
                )
                rows.append(row)
                write(stream, row)
            if (i + 1) % 8 == 0:
                elapsed = time.monotonic() - start
                print("screen", i + 1, calls, elapsed, flush=True)
                require(elapsed * 512 / (i + 1) < 1500, "projected screen budget")
    summary = totals(rows)
    word = choose(summary)
    sha = digest(out / "forecast.jsonl")
    (out / "forecast.jsonl").chmod(0o444)
    write_json(out / "decision.json", dict(summary=summary, selected=word, sha=sha))
    if word is not None:
        print("SEALED", sha, word, flush=True)
        for _ in range(90):
            if (out / "receipt").exists():
                break
            time.sleep(1)
        require(
            (out / "receipt").exists()
            and (out / "receipt").read_text().strip() == sha
            and digest(out / "forecast.jsonl") == sha,
            "receipt",
        )
        j = WORDS.index(word)
        with (out / "observed.jsonl").open("x") as stream:
            for i, item in enumerate(items):
                planes, seconds = infer(load(item), bank[[0, 1, 2, 3, 4, 5, 6 + j]], 1)
                cells = checked(planes, word_item(item, j), 1)
                write(
                    stream,
                    dict(
                        image=item["id"],
                        word=word,
                        planes=save("full-" + item["id"] + ".npy", planes),
                        seconds=seconds,
                        cells=cells,
                    ),
                )
                if (i + 1) % 8 == 0:
                    print("full", i + 1, calls, time.monotonic() - start, flush=True)
    write_json(
        out / "evidence.json",
        dict(
            calls=calls,
            seconds=time.monotonic() - start,
            placement=placement,
            forecast=sha,
            selected=word,
            observed=digest(out / "observed.jsonl") if word else None,
        ),
    )


def verify(folder, run, out):
    items, bank, control = load_inputs(folder)
    evidence = json.loads((run / "evidence.json").read_text())
    decision = json.loads((run / "decision.json").read_text())
    require(
        digest(run / "forecast.jsonl") == evidence["forecast"] == decision["sha"],
        "seal",
    )
    rows = list(map(json.loads, (run / "forecast.jsonl").read_text().splitlines()))
    require(len(rows) == 1536, "rows")
    for i, item in enumerate(items):
        base = np.load(run / ("control-" + item["id"] + ".npy"))
        for j, word in enumerate(WORDS):
            row = rows[3 * i + j]
            planes = np.load(run / (word + "-" + item["id"] + ".npy"))
            require(
                (row["image"], row["word"]) == (item["id"], word)
                and hashed(planes) == row["planes"]
                and hashed(base) == row["control"]
                and base.tobytes() == planes[:10].tobytes(),
                "archive",
            )
            cells = checked(planes, word_item(item, j), 0)
            require(
                cells == row["cells"]
                and measures(planes, [cells["00"], cells["01"]]) == row["metrics"],
                "replay",
            )
    summary = totals(rows)
    word = choose(summary)
    require(
        summary == decision["summary"]
        and word == decision["selected"] == evidence["selected"],
        "selection",
    )
    require(evidence["calls"] == 2048 + (512 if word else 0), "calls")
    result = dict(
        summary=summary,
        selected=word,
        images=[dict(image=r["image"], word=r["word"], **r["metrics"]) for r in rows],
        reference_gt=sum(r["metrics"]["N"] for r in rows if r["word"] == WORDS[0]),
    )
    if word:
        require(
            (run / "receipt").read_text().strip() == evidence["forecast"]
            and digest(run / "observed.jsonl") == evidence["observed"],
            "admission seal",
        )
        obs = list(map(json.loads, (run / "observed.jsonl").read_text().splitlines()))
        records = []
        j = WORDS.index(word)
        for i, (item, row) in enumerate(zip(items, obs, strict=True)):
            planes = np.load(run / ("full-" + item["id"] + ".npy"))
            require(
                row["image"] == item["id"]
                and row["word"] == word
                and hashed(planes) == row["planes"],
                "observed",
            )
            cells = checked(planes, word_item(item, j), 1)
            require(cells == row["cells"], "observed replay")
            prior = rows[3 * i + j]
            h0 = prior["cells"]["00"]["old"]["50"]["hits"]
            h1 = cells["11"]["old"]["50"]["hits"]
            p = set(prior["metrics"]["P"])
            e = set(prior["metrics"]["E"])
            a = {g for g, loc in h0.items() if loc >= 0 and h1[g] < 0}
            records.append(
                dict(
                    image=item["id"],
                    E=bool(e),
                    P=sorted(p),
                    A=sorted(a),
                    FP=sorted(p - a),
                    FN=sorted(a - p),
                    A_inside=sorted(a & e),
                    A_outside=sorted(a - e),
                )
            )
        result["observations"] = records
        result["support"] = {
            group: {
                key: dict(
                    images=sum(bool(r[key]) for r in subset),
                    gt=sum(len(r[key]) for r in subset),
                )
                for key in ("P", "A", "FP", "FN", "A_inside", "A_outside")
            }
            for group, subset in (
                ("natural", records),
                ("E", [r for r in records if r["E"]]),
                ("outside_E", [r for r in records if not r["E"]]),
            )
        }
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, args in (
        ("prepare", ("archive", "stage", "world", "out")),
        ("collect", ("folder", "out")),
        ("verify", ("folder", "run", "out")),
    ):
        p = sub.add_parser(mode)
        for arg in args:
            p.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    globals()[args.pop("mode")](**args)
