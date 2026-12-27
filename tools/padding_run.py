"""Collect v1.18 on one CUDA device, with a sealed A1 bridge before K=5."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
from pycocotools.coco import COCO

from attention import BLOCKS
from compare import gpu
from mask_export import SUBSETS, add_mask, block_masks
from padding_analysis import ENDS, analyze, bridge, pairs
from padding_check import preflight
from padding_study import (
    LOGIT_ATOL,
    active_rows,
    compare_active,
    diagnostic_images,
    hull_check,
    inherited_effect,
    local_effect,
    observe,
    prepare_feed,
    vocabulary_inputs,
)
from paired import (
    LOCATIONS,
    ROOT,
    assignment,
    checked,
    digest,
    hashed,
    load_image,
    replay,
    require,
    shards,
    table,
    winners,
    write_json,
)
from paired_cross import CASES, GROUP
from path_b import Filter
from postprocess import nms
from val_score import restored, suppress


class Detector:
    def __init__(self, run, name, model, image, feeds):
        content = model.SerializeToString()
        self.name = name
        self.run = run
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_profiling = True
        options.profile_file_prefix = str(run / name)
        provider = "CUDAExecutionProvider"
        self.net = ort.InferenceSession(
            content,
            options,
            providers=[
                (provider, dict(use_tf32=0, cudnn_conv_algo_search="HEURISTIC"))
            ],
        )
        actual = self.net.get_provider_options()[provider]
        require(
            self.net.get_providers()[0] == provider
            and actual["use_tf32"] == "0"
            and actual["cudnn_conv_algo_search"] == "HEURISTIC",
            actual,
        )
        self.profile = True
        self.count = len(self.net.get_outputs())
        self.bound = {}
        uploads = {}
        for case, feed in feeds.items():
            start = perf_counter()
            buffers = {key: gpu(array) for key, array in feed.items()}
            binding = self.net.io_binding()
            binding.bind_ortvalue_input("images", image)
            for key, buffer in buffers.items():
                binding.bind_ortvalue_input(key, buffer)
            binding.synchronize_inputs()
            seconds = perf_counter() - start
            for key, buffer in buffers.items():
                require(hashed(buffer.numpy()) == hashed(feed[key]), key)
            uploads[case] = dict(
                seconds=seconds,
                bytes=sum(array.nbytes for array in feed.values()),
                hashes={key: hashed(array) for key, array in feed.items()},
            )
            capacity = feed["text"].shape[1]
            output = ort.OrtValue.ortvalue_from_shape_and_type(
                (1, 4 + capacity, LOCATIONS), np.float32, "cuda", 0
            )
            binding.bind_ortvalue_output("output0", output)
            for value in self.net.get_outputs()[1:]:
                binding.bind_output(value.name, "cpu")
            self.bound[case] = binding, output, buffers
        write_json(
            run / f"{name}-graph.json",
            dict(
                sha256=hashlib.sha256(content).hexdigest(),
                provider=actual,
                uploads=uploads,
            ),
        )

    def infer(self, case, active, workspace=None):
        binding, output, buffers = self.bound[case]
        start = perf_counter()
        self.net.run_with_iobinding(binding)
        binding.synchronize_outputs()
        elapsed = perf_counter() - start
        start = perf_counter()
        raw = output.numpy()[0]
        readback = perf_counter() - start
        if self.profile:
            path = Path(self.net.end_profiling())
            placement = {
                event["name"]: event["args"]["provider"]
                for event in json.loads(path.read_text())
                if event.get("args", {}).get("provider")
            }
            require("CUDAExecutionProvider" in placement.values(), self.name)
            write_json(self.run / f"{self.name}-placement.json", placement)
            self.profile = False
        if workspace is not None:
            direct = workspace.select(output, active).copy()
            require(
                np.array_equal(replay(*winners(raw, active)), direct), "Direct parity"
            )
            require(np.array_equal(nms(direct), suppress(direct)[0]), "NMS parity")
        probes = (
            [value.numpy().copy() for value in binding.get_outputs()[1:]]
            if self.count > 1
            else []
        )
        return raw, probes, elapsed, readback


def save(folder, number, names, records):
    dense, labels, raw, active = zip(*(records[name] for name in names), strict=True)
    np.savez(
        folder / f"{number}.npz",
        id=number,
        names=names,
        dense=dense,
        labels=labels,
        raw=raw,
        active=active,
    )


def compact(raw, active):
    return *winners(raw, active), hashed(raw), hashed(raw[: 4 + active])


def seal(run, phase, items, names, start):
    files = {
        str(path.relative_to(run)): digest(path) for path in (run / phase).iterdir()
    }
    require(all(f"{phase}/{item['id']}.npz" in files for item in items), phase)
    write_json(
        run / f"{phase}.json",
        dict(
            files=files,
            names=list(names),
            ids=[item["id"] for item in items],
            identity=digest(run / "identity.json"),
            seconds=perf_counter() - start,
        ),
    )
    print("Sealed", phase, len(items), perf_counter() - start, flush=True)


def projection(folder, start, done, total):
    elapsed = perf_counter() - start
    size = sum(path.stat().st_size for path in folder.glob("*.npz"))
    extra = size * (total - done) / done
    print(
        folder.name,
        done,
        "seconds",
        round(elapsed, 2),
        "projected seconds",
        round(elapsed * total / done),
        "projected GiB",
        round(size * total / done / 2**30, 2),
        flush=True,
    )
    require(shutil.disk_usage(folder).free > extra + 2**30, "Insufficient scratch")


def archived(archive, images, sample):
    identity = digest(archive / "identity.json")
    ids = {item["id"] for item in sample}
    result = defaultdict(dict)
    for start, items in shards(images):
        directory = archive / GROUP / str(start)
        stamp = json.loads((directory / "seal.json").read_text())
        require(
            stamp["identity"] == identity
            and stamp["start"] == start
            and stamp["ids"] == [item["id"] for item in items],
            directory,
        )
        for key, case in zip(ENDS, CASES, strict=True):
            path = directory / (case + ".npz")
            require(digest(path) == stamp["hashes"][path.name], path)
            with np.load(path) as source:
                signatures = source["raw"]
            for index, (number, dense, labels, rows, kept) in enumerate(
                checked(path, items)
            ):
                if number in ids:
                    result[number][key] = (
                        signatures[index],
                        hashed(dense),
                        hashed(labels),
                        rows.copy(),
                        kept.copy(),
                    )
    require(set(result) == ids, "A1 coverage")
    return result


def probes_for_image(number, records, traced):
    probes = {}
    for key in SUBSETS:
        raw, taps, *_ = traced.infer(key, 1)
        require(hashed(raw) == records[key][2], f"A probe {number} {key}")
        probes[key] = taps
    for pos, block in enumerate(BLOCKS):
        section = slice(4 * pos, 4 * pos + 4)
        for key in SUBSETS:
            if key[pos] == "1":
                continue
            toggle = key[:pos] + "1" + key[pos + 1 :]
            for left, right in zip(
                probes[key][: 4 * pos], probes[toggle][: 4 * pos], strict=True
            ):
                require(np.array_equal(left, right), "Downstream changed upstream")
            effect = local_effect(probes[key][section], probes[toggle][section], 1)
            yield dict(image=number, base=key, block=block, **effect)
        for earlier in range(pos):
            toggle = SUBSETS[8 >> earlier]
            before, after = probes["0000"][section], probes[toggle][section]
            effect = inherited_effect(before, after, 1)
            yield dict(
                image=number,
                upstream=BLOCKS[earlier],
                block=block,
                active_delta=float(abs(before[0][..., 0] - after[0][..., 0]).max()),
                **effect,
            )


def diagnostic(run, archive, images, image, workspace, truth, text):
    from backends import upload

    start = perf_counter()
    folder = run / "A"
    folder.mkdir()
    sample = diagnostic_images(images)
    reference = archived(archive, images, sample)
    print("Reference verified", len(reference), flush=True)
    feeds = {key: dict(text=text, **block_masks(1, key)) for key in SUBSETS}
    shared = Detector(
        run,
        "shared",
        onnx.load("world-mask.onnx"),
        image,
        {key: dict(text=text, keep=feeds[key]["keep_12"]) for key in ENDS},
    )
    model = add_mask(onnx.load("world.onnx"), independent=True)
    ordinary = Detector(run, "independent", model, image, feeds)
    traced = Detector(run, "probe", observe(model), image, feeds)
    local, inherited, endpoints = [], [], []
    done = 0
    for tranche in (sample[:64], sample[64:]):
        predictions = defaultdict(list)
        cached = defaultdict(dict)
        for item in tranche:
            number = item["id"]
            upload(image, load_image(item))
            for key in ENDS:
                signature, dense_hash, label_hash, rows, kept = reference[number][key]
                for net in (shared, ordinary):
                    raw = net.infer(key, 1, workspace)[0]
                    dense, labels, sha, active = compact(raw, 1)
                    require(
                        sha == signature
                        and hashed(dense) == dense_hash
                        and hashed(labels) == label_hash,
                        f"Bridge {number} {net.name} {key}: {sha} != {signature}",
                    )
                    direct = replay(dense, labels)
                    selected = nms(direct)
                    require(
                        np.array_equal(direct, rows)
                        and np.array_equal(selected, kept)
                        and restored(selected, item, [1]) == restored(kept, item, [1]),
                        "A1 replay",
                    )
                    endpoints.append(
                        dict(image=number, subset=key, graph=net.name, sha=sha)
                    )
                predictions[key].extend(restored(selected, item, [1]))
                cached[number][key] = dense, labels, sha, active
        bridge(truth, tranche, predictions, archive)
        print("Bridge passed", len(tranche), flush=True)
        for item in tranche:
            number = item["id"]
            upload(image, load_image(item))
            records = cached.pop(number)
            for key in SUBSETS[1:-1]:
                records[key] = compact(ordinary.infer(key, 1)[0], 1)
            for row in probes_for_image(number, records, traced):
                (inherited if "upstream" in row else local).append(row)
            save(folder, number, SUBSETS, records)
            done += 1
            if done % 8 == 0 or done == len(sample):
                projection(folder, start, done, len(sample))
    require(
        len(local) == 6272 and len(inherited) == 1176 and len(endpoints) == 784,
        "A coverage",
    )
    for name, rows in (
        ("local", local),
        ("inherited", inherited),
        ("bridge", endpoints),
    ):
        table(folder / f"{name}.csv", rows)
    seal(run, "A", sample, SUBSETS, start)
    analyze(run, "A", archive)


def probe_fill(raw, cases, probe):
    traces = {}
    for name in cases:
        output, taps, *_ = probe.infer(name, 5)
        require(hashed(output) == hashed(raw[name]), f"Vocabulary probe parity {name}")
        require(
            all(np.isfinite(value).all() for value in taps),
            "Nonfinite vocabulary probe",
        )
        traces[name] = taps
    rows = []
    for name, taps in traces.items():
        for pos, block in enumerate(BLOCKS):
            section = slice(4 * pos, 4 * pos + 4)
            logits, maximum, gate, features = taps[section]
            left, base, sigmoid, gated = traces["mask"][section]
            require(
                np.array_equal(
                    maximum, logits[..., : 5 if name == "mask" else 80].max(-1)
                ),
                "Effective maximum",
            )
            delta = abs(maximum - base)
            rows.append(
                dict(
                    name=name,
                    block=block,
                    **hull_check(logits, 5),
                    active_delta=float(abs(logits[..., :5] - left[..., :5]).max()),
                    maximum_delta=float(delta.max()),
                    maximum_excess=int((delta > LOGIT_ATOL).sum()),
                    gate_delta=float(abs(gate - sigmoid).max()),
                    feature_delta=float(abs(features - gated).max()),
                )
            )
    return rows


def counterexample(folder, number, name, raw, ordinary, probe):
    print("Pausing for first counterexample", number, name, flush=True)
    pair = ("mask", name)
    np.savez(
        folder / f"counterexample-{name}.npz",
        image=number,
        **{key: raw[key] for key in pair},
    )
    traces = []
    for attempt in range(2):
        for case in pair:
            repeated = ordinary.infer(case, 5)[0]
            require(
                hashed(repeated) == hashed(raw[case]), "Nonrepeatable counterexample"
            )
        traces.append(probe_fill(raw, pair, probe))
    require(traces[0] == traces[1], "Probe nonrepeatability")
    write_json(
        folder / f"counterexample-{name}.json",
        dict(image=number, case=name, replays=traces),
    )
    for row in traces[0]:
        if row["name"] != name:
            continue
        if (
            row["wins"]
            and row["maximum_delta"]
            and not row["active_delta"]
            and row["peak_margin"] <= LOGIT_ATOL
        ):
            print("Localized repeatable spare win", row, flush=True)
            return
        require(
            not any(
                row[field]
                for field in (
                    "active_delta",
                    "maximum_delta",
                    "gate_delta",
                    "feature_delta",
                )
            ),
            "Unresolved upstream divergence",
        )
    raise ValueError("Unresolved detector divergence")


def prospective(run, images, image, workspace, truth, blanks):
    from backends import upload

    start = perf_counter()
    folder = run / "B"
    folder.mkdir()
    active = active_rows(np.load("world.npy"), truth.cats)
    require(
        hashed(active)
        == "4ba102eef38306f679f7abeca5aca8acb385230f3c815ef5fa99b998fb32833d",
        "Active bytes",
    )
    feeds = dict(vocabulary_inputs(active, blanks))
    names = list(feeds)
    preparation = []
    for iteration in range(100):
        offset = iteration % len(names)
        for name in names[offset:] + names[:offset]:
            previous = perf_counter()
            prepare_feed(name, active, blanks)
            preparation.append(dict(name=name, seconds=perf_counter() - previous))
    table(folder / "preparation.csv", preparation)
    for feed in feeds.values():
        require(hashed(feed["text"][:, :5]) == hashed(active), "Active rows changed")
    fixed = {name: feed for name, feed in feeds.items() if name != "exact"}
    model = onnx.load("world-mask.onnx")
    ordinary = Detector(run, "vocabulary", model, image, fixed)
    probe = Detector(run, "vocabulary-probe", observe(model), image, fixed)
    exact = Detector(
        run, "exact", onnx.load("world.onnx"), image, dict(exact=feeds["exact"])
    )
    differences, traces, times = [], [], []
    resolved = set()
    for index, item in enumerate(images):
        number = item["id"]
        before = perf_counter()
        sample = load_image(item)
        prepared = perf_counter()
        upload(image, sample)
        uploaded = perf_counter()
        raw, records = {}, {}
        shift = index % len(names)
        for name in names[shift:] + names[:shift]:
            detector = exact if name == "exact" else ordinary
            output, _, seconds, readback = detector.infer(
                name, 5, workspace if index < 64 else None
            )
            raw[name] = output
            records[name] = compact(output, 5)
            times.append(
                dict(
                    image=number,
                    name=name,
                    prepare=prepared - before,
                    upload=uploaded - prepared,
                    detector=seconds,
                    readback=readback,
                    bytes=output.nbytes,
                )
            )
        observations = probe_fill(raw, fixed, probe) if index < 64 else []
        traces.extend(dict(image=number, **row) for row in observations)
        for name in ("repeat", "mean"):
            if name not in resolved and (
                records[name][3] != records["mask"][3]
                or any(row["wins"] for row in observations if row["name"] == name)
            ):
                counterexample(folder, number, name, raw, ordinary, probe)
                resolved.add(name)
        cache = {}
        for left, right in pairs(names):
            key = records[left][3], records[right][3]
            if key not in cache:
                cache[key] = compare_active(raw[left], raw[right])
            differences.append(
                dict(image=number, reference=left, variant=right, **cache[key])
            )
        save(folder, number, names, records)
        if index + 1 == 64 or (index + 1) % 100 == 0:
            projection(folder, start, index + 1, len(images))
    require(
        len(traces) == 64 * len(fixed) * 4
        and len(differences) == len(list(pairs(names))) * 5000,
        "B coverage",
    )
    table(folder / "comparisons.csv", differences)
    table(folder / "probes.csv", traces)
    table(folder / "times.csv", times)
    seal(run, "B", images, names, start)


def collect(run, archive, revision, device, blank_path):
    run.mkdir()
    identity = json.loads((archive / "identity.json").read_text())
    require(
        identity["binary"] == digest("filter-80.so") and ort.__version__ == "1.20.2",
        "Runtime",
    )
    text = preflight(archive, Path("."))["text"]
    images = assignment(archive)
    with np.load(blank_path) as data:
        tokens, blanks = data["tokens"], data["embeddings"]
    require(
        tokens.tolist() == [[49406, 49407] + [0] * 75] * 2
        and blanks.shape == (2, 512)
        and all(
            hashed(row)
            == "44cdea87fa655cc893b49f4542e2c0e59211e539df4b3ab05304b7238ecc432c"
            for row in blanks
        ),
        "Blank controls",
    )
    paths = [
        ROOT / "V1_18_PROTOCOL.md",
        ROOT / "model/native/mask_export.py",
        ROOT / "model/native/padding_study.py",
        ROOT / "results/paired/traces.csv",
        *sorted((ROOT / "tools").glob("padding*.py")),
    ]
    write_json(
        run / "identity.json",
        dict(
            revision=revision,
            reference=digest(archive / "identity.json"),
            device=device,
            blank=digest(blank_path),
            ort=ort.__version__,
            numpy=np.__version__,
            sources={str(path.relative_to(ROOT)): digest(path) for path in paths},
        ),
    )
    with redirect_stdout(None):
        truth = COCO("instances_val2017.json")
    image = gpu(np.zeros((1, 3, 1280, 1280), np.float32))
    with Filter() as workspace:
        diagnostic(run, archive, images, image, workspace, truth, text)
        prospective(run, images, image, workspace, truth, blanks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision")
    parser.add_argument("device")
    parser.add_argument("blanks", type=Path)
    args = parser.parse_args()
    collect(args.run, args.archive, args.revision, args.device, args.blanks)
