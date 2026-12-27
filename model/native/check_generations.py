"""CPU smoke or D64 parity for text-prompted YOLOE. Never selects a GPU by default."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from open_runtime import ranked_rows
from paired import digest, hashed, load_image, replay, require, winners, write_json
from postprocess import nms
from vocabulary import COCO

BOX_ATOL = 0.05
SCORE_ATOL = 0.0001
MANIFEST = "fe2a971b1a138bea4995f1c610486da18c05ce87056b23576201c54659062316"


def selection(dense, ranked, cutoff=0.15):
    scores = dense[4:]
    if ranked is None:
        rows = nms(replay(*winners(dense, len(scores)), cutoff))
        return {(int(row[0]), int(row[1])) for row in rows}, 0
    ranked_rows(ranked, len(scores), 0)
    values = ranked[0, :, 4]
    best = scores.max(axis=0)
    boundary = np.partition(best, -300)[-300]
    eligible = np.flatnonzero(best >= boundary)
    expected = np.partition(scores[:, eligible].ravel(), -300)[-300:]
    np.testing.assert_array_equal(values, np.sort(expected)[::-1])
    ordered = ranked_keys(dense, ranked, eligible)
    selected = set(ordered)
    require(len(selected) == 300, "Duplicate anchor/class")
    anchors = {anchor for anchor, _ in selected}
    mandatory = set(np.flatnonzero(best > boundary))
    require(len(anchors | mandatory) <= 300, "Impossible first-stage TopK")
    return selected, int(np.count_nonzero(scores == values[-1]))


def ranked_keys(dense, ranked, eligible=None):
    scores = dense[4:]
    if eligible is None:
        best = scores.max(axis=0)
        eligible = np.flatnonzero(best >= np.partition(best, -300)[-300])
    ordered = []
    for row in ranked[0]:
        label = int(row[5])
        locations = eligible[scores[label, eligible] == row[4]]
        matches = locations[np.all(dense[:4, locations].T == row[:4], axis=1)]
        require(len(matches) == 1, "Missing or ambiguous ranked box/class")
        ordered.append((int(matches[0]), label))
    return ordered


def retained(raw, keys, cutoff):
    return {key for key in keys if raw[4 + key[1], key[0]] >= np.float32(cutoff)}


def inspect_pair(first, second):
    left, ranked = first
    right, other = second
    require(left.shape == right.shape and left.shape[1] == 33600, "Dense shape")
    require((ranked is None) == (other is None), "Decoder mismatch")
    for raw in (left, right):
        require(raw.dtype == np.float32 and np.isfinite(raw).all(), "Bad dense data")
        require(raw[4:].min() >= 0 and raw[4:].max() <= 1, "Bad score")
    delta = abs(left - right)
    box, score = float(delta[:4].max()), float(delta[4:].max())
    failures = []
    if box > BOX_ATOL or score > SCORE_ATOL:
        failures.append("numeric")
    original, ties = selection(left, ranked)
    exported, other_ties = selection(right, other)
    if ranked is not None:
        for raw, rows, missing in (
            (left, ranked, original - exported),
            (right, other, exported - original),
        ):
            cap = float(rows[0, -1, 4])
            for anchor, label in missing:
                value = float(raw[4 + label, anchor])
                if value - cap > 2 * score:
                    failures.append("away_from_cap")
                    break
    decisions = {}
    for cutoff in (0.15, 0.001):
        if ranked is None:
            native, ort_keys = original, exported
            if cutoff != 0.15:
                native = selection(left, None, cutoff)[0]
                ort_keys = selection(right, None, cutoff)[0]
        else:
            native = retained(left, original, cutoff)
            ort_keys = retained(right, exported, cutoff)
        if native != ort_keys:
            failures.append(f"decision_{cutoff}")
        decisions[str(cutoff)] = dict(
            counts=[len(native), len(ort_keys)],
            lost=sorted(native - ort_keys),
            gained=sorted(ort_keys - native),
        )
    stats = dict(
        box=box,
        score=score,
        failures=failures,
        decisions=decisions,
        box_index=np.unravel_index(delta[:4].argmax(), delta[:4].shape),
        score_index=np.unravel_index(delta[4:].argmax(), delta[4:].shape),
        cap_swaps=len(original - exported) if ranked is not None else 0,
        cap_multiplicity=[ties, other_ties],
    )
    for field in ("box_index", "score_index"):
        stats[field] = list(map(int, stats[field]))
    if ranked is not None:
        stats["cap_scores"] = [float(rows[0, -1, 4]) for rows in (ranked, other)]
        stats["lost"] = sorted(original - exported)
        stats["gained"] = sorted(exported - original)
    return stats


def compare(first, second):
    stats = inspect_pair(first, second)
    require(not stats["failures"], stats)
    return stats


def session(path, cuda, profile=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = path
    if cuda:
        require(os.getenv("NVIDIA_TF32_OVERRIDE") == "0", "Disable TF32 before launch")
    provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
    settings = {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"} if cuda else {}
    result = ort.InferenceSession(path, options, providers=[(provider, settings)])
    require(result.get_providers()[0] == provider, "Provider fallback")
    if cuda:
        actual = result.get_provider_options()[provider]
        require(
            all(actual.get(key) == value for key, value in settings.items()), actual
        )
    require(
        [item.name for item in result.get_inputs()] == ["images", "text"],
        "Static graph",
    )
    return result


def remap(dense, ranked):
    restored = np.concatenate((dense[:4], dense[4:][::-1]))
    if ranked is not None:
        ranked = ranked.copy()
        ranked[:, :, 5] = 4 - ranked[:, :, 5]
    return restored, ranked


def fusion_control(net, image, text):
    import torch

    head = net.model[-1]
    tensor = torch.from_numpy(image)
    words = torch.from_numpy(text)
    base = words[:, :5]

    def scores(features):
        _, branches = net.predict(tensor, tpe=features)
        return branches["one2one"]["scores"].sigmoid()

    dynamic = scores(base)
    head.fuse(head.get_tpe(base))
    require(head.is_fused, "Expected static control")
    frozen = scores(base)
    torch.testing.assert_close(frozen, dynamic, atol=SCORE_ATOL, rtol=0)
    torch.testing.assert_close(
        frozen, scores(words[:, [5, 1, 2, 3, 4]]), atol=0, rtol=0
    )
    return float((frozen - dynamic).abs().max())


def check(tag, items, cuda, folder=None, audit=None):
    import torch
    from ultralytics import YOLOE
    from open_setup import MODELS
    from prompts import Vocabulary, check as checksum

    checkpoint, sha = MODELS[tag]
    checksum(checkpoint, sha)
    net = YOLOE(checkpoint).model.float().cpu().eval()
    head = net.model[-1]
    ranked = tag == "yoloe26"
    require(
        head.end2end == ranked and not head.is_fused and not head.export,
        "Native branch",
    )
    text = Vocabulary(tag).features(COCO)
    original = net.get_text_pe(list(COCO), without_reprta=True).cpu().numpy()
    np.testing.assert_allclose(text, original, atol=1e-6, rtol=0)
    if folder is None:
        np.save(tag + "-80.npy", text)
    else:
        np.testing.assert_array_equal(np.load(tag + "-80.npy"), text)
    production = session(tag + ".onnx", cuda)
    probe = session(tag + "-probe.onnx", cuda) if ranked else None
    cases = dict(
        one=[0],
        five=list(range(5)),
        reverse=list(reversed(range(5))),
        edit=[5, 1, 2, 3, 4],
        restore=list(range(5)),
        all=list(range(80)),
    )
    records = []
    for item in items:
        if cuda:
            require(not Path("overlap").exists(), "Device isolation lost")
        image = load_image(item)
        for name, indices in cases.items():
            features = np.ascontiguousarray(text[:, indices])
            feed = {"images": image, "text": features}
            (result,) = production.run(None, feed)
            native, branches = net.predict(
                torch.from_numpy(image), tpe=torch.from_numpy(features)
            )
            detection, _ = native
            channels = 4 + len(indices)
            if ranked:
                require(
                    detection.shape == (1, 300, 6 + head.nm), "Native ranked layout"
                )
                dense = head._inference(branches["one2one"])[0, :channels].numpy()
                before = dense, detection[:, :, :6].numpy()
                instrumented, raw = probe.run(None, feed)
                after = raw[0], result
            else:
                require(
                    detection.shape == (1, channels + head.nm, 33600),
                    "Native dense layout",
                )
                before = detection[0, :channels].numpy(), None
                after = result[0], None
            require(after[0].shape == (channels, 33600), "Active width")
            try:
                stats = inspect_pair(before, after)
                if audit is not None:
                    audit(stats, before, after, item, name)
            except (ValueError, AssertionError):
                if folder is not None:
                    np.savez(
                        folder / f"invalid-{tag}-{item['id']}-{name}.npz",
                        image=image,
                        text=features,
                        native=before[0],
                        exported=after[0],
                        **(
                            dict(
                                native_ranked=before[1],
                                ranked=result,
                                probe=instrumented,
                            )
                            if ranked
                            else {}
                        ),
                    )
                raise
            if ranked and not np.array_equal(result, instrumented):
                stats["failures"].append("probe")
            if name == "five":
                baseline = before, after
            if name in ("reverse", "edit", "restore"):
                for reference, current in zip(baseline, (before, after), strict=True):
                    if name == "reverse":
                        mapped = remap(*current)
                        inverse = inspect_pair(reference, mapped)
                        if audit is not None:
                            audit(inverse, reference, mapped, item, name)
                        stats.setdefault("inverse", []).append(inverse)
                        if inverse["failures"]:
                            stats["failures"].append("inverse")
                    elif name == "edit":
                        change = float(abs(reference[0][4] - current[0][4]).max())
                        stats.setdefault("edit", []).append(change)
                        if change <= 1e-6 or not (
                            np.array_equal(reference[0][:4], current[0][:4])
                            and np.array_equal(reference[0][5:], current[0][5:])
                        ):
                            stats["failures"].append("edit")
                    else:
                        if not np.array_equal(reference[0], current[0]) or (
                            ranked and not np.array_equal(reference[1], current[1])
                        ):
                            stats["failures"].append("restore")
            if ranked and name == "all" and len(items) == 1 and not cuda:
                stats["static_delta"] = fusion_control(net, image, text)
            if audit is not None:
                extra = stats["deployment"]
                extra.extend(
                    reason
                    for reason in stats["failures"]
                    if reason not in ("numeric", "inverse") and reason not in extra
                )
                for inverse in stats.get("inverse", []):
                    extra.extend(
                        "inverse_" + reason for reason in inverse["deployment"]
                    )
            record = dict(
                tag=tag, image=item["id"], case=name, output=hashed(result), **stats
            )
            if folder is not None:
                write_json(folder / f"{tag}-{item['id']}-{name}.json", record)
                for failure in set(stats["failures"] + stats.get("deployment", [])):
                    path = folder / f"first-{tag}-{failure}.npz"
                    if not path.exists():
                        arrays = dict(
                            image=image,
                            text=features,
                            native=before[0],
                            exported=after[0],
                            metadata=json.dumps(record),
                        )
                        if ranked:
                            arrays.update(
                                native_ranked=before[1],
                                ranked=result,
                                probe=instrumented,
                            )
                        if name in ("reverse", "edit", "restore"):
                            arrays.update(
                                five_native=baseline[0][0], five_exported=baseline[1][0]
                            )
                            if ranked:
                                arrays.update(
                                    five_native_ranked=baseline[0][1],
                                    five_ranked=baseline[1][1],
                                )
                        np.savez(path, **arrays)
            else:
                require(not stats["failures"], record)
            records.append(record)
            print(json.dumps(record), flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d64", action="store_true")
    parser.add_argument("--cuda-ort", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    manifest = Path("manifest.json")
    require(digest(manifest) == MANIFEST, "Wrong val2017 manifest")
    images = json.loads(manifest.read_text())["images"]
    with torch.inference_mode():
        for tag in ("yoloe26", "yoloe"):
            check(tag, images[: 64 if args.d64 else 1], args.cuda_ort)
