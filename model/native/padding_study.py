"""CPU controls for the v1.18 World attention and vocabulary experiments."""

import csv
from itertools import combinations

import numpy as np
import onnx

from attention import BLOCKS
from mask_export import SUBSETS
from paired import ROOT, replay, require
from postprocess import nms
from vocabulary import COCO

WORDS = ("person", "chair", "book", "bottle", "cup")
CHANNEL_IDS = (1, 62, 84, 44, 47)
SCORE_ATOL = 1e-6
BOX_ATOL = 1e-3
LOGIT_ATOL = 1e-5


def diagnostic_images(images):
    events = set()
    with (ROOT / "results/paired/traces.csv").open() as source:
        for row in csv.DictReader(source):
            if (
                row["reference"] == "A1-world-ort32-mask"
                and row["variant"] == "A1-world-ort32-zero_control"
                and float(row["cutoff"]) == 0.15
                and float(row["iou"]) in (0.5, 0.75)
            ):
                number = int(row["image"])
                require(images[int(row["index"])]["id"] == number, "A1 image order")
                events.add(number)
    selected = [
        item for index, item in enumerate(images) if index < 64 or item["id"] in events
    ]
    require(
        len(events) == 133
        and len({item["id"] for item in selected}) == len(selected) == 196,
        "A1 sample",
    )
    return selected


def observe(model):
    """Run only after collecting the ordinary detector output for parity."""
    nodes = {node.name: node for node in model.graph.node}
    for block in BLOCKS:
        for suffix, rank in (
            ("Einsum", 5),
            ("ReduceMax", 4),
            ("Sigmoid", 4),
            ("Reshape_3", 4),
        ):
            node = nodes[f"/model.{block}/attn/{suffix}"]
            model.graph.output.append(
                onnx.helper.make_tensor_value_info(
                    node.output[0], onnx.TensorProto.FLOAT, [None] * rank
                )
            )
    onnx.checker.check_model(model)
    return model


def local_effect(off, on, active):
    """Compare the same block on a matched edge of the intervention cube."""
    logits, maximum, gate, feature = off
    other, admitted, new_gate, new_feature = on
    require(1 <= active < logits.shape[-1] == 80, "Expected spare rows")
    require(all(np.isfinite(value).all() for value in (*off, *on)), "Invalid probe")
    require(np.array_equal(logits, other), "Pre-mask logits changed on local toggle")
    require(np.array_equal(maximum, logits[..., :active].max(-1)), "Masked maximum")
    require(np.array_equal(admitted, logits.max(-1)), "Admitted maximum")
    margin = logits[..., active:].max(-1) - maximum
    wins = margin > 0
    require(
        np.array_equal(gate[~wins], new_gate[~wins]), "Gate moved without local win"
    )
    return dict(
        wins=int(wins.sum()),
        ties=int((margin == 0).sum()),
        peak_margin=float(margin.max()),
        gate_delta=float(abs(new_gate - gate).max()),
        feature_delta=float(abs(new_feature - feature).max()),
    )


def inherited_effect(before, after, active):
    """Compare a downstream block held masked across an upstream toggle."""
    nonwinning = []
    for logits, maximum, gate, feature in (before, after):
        require(1 <= active < logits.shape[-1], "Expected spare rows")
        require(
            np.array_equal(maximum, logits[..., :active].max(-1)),
            "Expected masked block",
        )
        nonwinning.append(logits[..., active:].max(-1) <= maximum)
    eligible = nonwinning[0] & nonwinning[1]
    changed = before[2] != after[2]
    return dict(
        eligible=int(eligible.sum()),
        changed=int((changed & eligible).sum()),
        feature_delta=float(abs(after[3] - before[3]).max()),
    )


def hull_check(logits, active):
    """Test the spare maximum against the active maximum on the same visual input."""
    require(
        1 <= active < logits.shape[-1] and np.isfinite(logits).all(), "Invalid logits"
    )
    margin = logits[..., active:].max(-1) - logits[..., :active].max(-1)
    wins = np.flatnonzero(margin > 0)
    return dict(
        wins=len(wins),
        first=int(wins[0]) if len(wins) else None,
        peak_margin=float(margin.max()),
        within_tolerance=bool(margin.max() <= LOGIT_ATOL),
    )


def attribution(hits):
    """Binary GT status per subset. Keep non-monotone responses and cancellations."""
    require(
        set(hits) == set(SUBSETS) and all(value in (0, 1) for value in hits.values()),
        "Incomplete GT response",
    )
    status = {key: int(value) for key, value in hits.items()}
    changed = {key for key in SUBSETS if status[key] != status["0000"]}
    minimal = [
        key
        for key in sorted(changed)
        if not any(
            other != key and int(other, 2) & int(key, 2) == int(other, 2)
            for other in changed
        )
    ]
    edges, interactions = {}, {}
    for base in SUBSETS:
        available = [pos for pos, bit in enumerate(base) if bit == "0"]
        for pos in available:
            toggle = base[:pos] + "1" + base[pos + 1 :]
            edges[base, BLOCKS[pos]] = status[toggle] - status[base]
        for first, second in combinations(available, 2):
            both = int(base, 2) | (8 >> first) | (8 >> second)
            delta = (
                status[f"{both:04b}"]
                - status[base]
                - edges[base, BLOCKS[first]]
                - edges[base, BLOCKS[second]]
            )
            if delta:
                interactions[base, BLOCKS[first], BLOCKS[second]] = delta
    reversals = [edge for edge, delta in edges.items() if edge[0] in changed and delta]
    return dict(
        minimal=minimal, edges=edges, reversals=reversals, interactions=interactions
    )


def active_rows(embeddings, categories):
    require(
        embeddings.dtype == np.float32
        and embeddings.shape == (1, 80, 512)
        and np.isfinite(embeddings).all(),
        "World embeddings",
    )
    require(
        tuple(categories[number]["name"] for number in CHANNEL_IDS) == WORDS,
        "Channel map",
    )
    require(
        tuple(categories[number]["name"] for number in sorted(categories)) == COCO,
        "COCO order",
    )
    return np.ascontiguousarray(embeddings[:, [COCO.index(word) for word in WORDS]])


def score_vocabulary(truth, images, detections, channels=CHANNEL_IDS):
    """Consume one ordered (image ID, NMS rows) stream for one cutoff."""
    from paired import shards
    from val_score import Pool, restored

    require(sorted(channels) == sorted(CHANNEL_IDS), "Unexpected categories")
    pool = Pool(truth, [item["id"] for item in images], sorted(channels))
    stream = iter(detections)
    for _, items in shards(images):
        predictions = []
        for item in items:
            number, rows = next(stream, (None, None))
            require(number == item["id"], "Detection coverage")
            require(
                np.isin(rows[:, 1], np.arange(len(channels))).all(), "Invalid channel"
            )
            predictions.extend(restored(rows, item, channels))
        pool.add([item["id"] for item in items], predictions)
    require(next(stream, None) is None, "Unexpected detections")
    metrics = pool.finish()
    if len(images) == 5000:
        require(len(pool.ledger) == 15585, "Vocabulary eligibility")
    return pool, metrics


def vocabulary_inputs(active, blanks):
    """Build detector feeds from frozen rows and isolated CPU encodings."""
    require(
        active.shape == (1, 5, 512)
        and active.dtype == np.float32
        and np.isfinite(active).all(),
        "Active rows",
    )
    require(
        blanks.shape == (2, 512)
        and blanks.dtype == np.float32
        and np.isfinite(blanks).all(),
        "Blank rows",
    )
    names = ["mask", "zero", "repeat", "mean", "empty"]
    if blanks[0].tobytes() != blanks[1].tobytes():
        names.append("space")
    for name in (*names, "exact"):
        yield name, prepare_feed(name, active, blanks)


def prepare_feed(name, active, blanks):
    if name == "exact":
        return dict(text=active)
    if name == "mean":
        fill = active.mean(axis=1, keepdims=True)
    elif name == "repeat":
        fill = active[:, :1]
    elif name in ("zero", "mask"):
        fill = 0
    else:
        fill = blanks[("empty", "space").index(name)]
    text = np.empty((1, 80, 512), np.float32)
    text[:, :5], text[:, 5:] = active, fill
    keep = (np.arange(80) < (5 if name == "mask" else 80)).reshape(1, 1, 1, 1, 80)
    return dict(text=text, keep=keep)


def decisions(planes):
    labels = planes[4:].argmax(0)
    rows = replay(np.vstack((planes[:4], planes[4:].max(0))), labels)
    ranked = rows[np.argsort(-rows[:, 2], kind="stable")]
    return labels, rows[:, :2], ranked[:, :2], nms(rows)[:, :2]


def compare_active(reference, candidate):
    """Separate byte, absolute-error and pre-GT decision checks at 0.15."""
    for output in (reference, candidate):
        require(
            output.ndim == 2
            and output.shape[0] in (9, 84)
            and output.dtype == np.float32
            and np.isfinite(output).all(),
            "Invalid detector output",
        )
    left, right = reference[:9], candidate[:9]
    require(left.shape == right.shape, "Detector locations")
    different = left.view(np.uint32) != right.view(np.uint32)
    changed = np.flatnonzero(different.any(axis=0))
    delta = abs(right - left)
    score, box = float(delta[4:].max()), float(delta[:4].max())
    flips = 0
    candidates = ranking = survivors = True
    if len(changed):
        before, after = decisions(left), decisions(right)
        flips = int((before[0] != after[0]).sum())
        candidates, ranking, survivors = (
            np.array_equal(first, second)
            for first, second in zip(before[1:], after[1:], strict=True)
        )
    return dict(
        byte_identical=not len(changed),
        changed=len(changed),
        first=(int(changed[0]), int(different[:, changed[0]].argmax()))
        if len(changed)
        else None,
        flips=flips,
        candidates_identical=candidates,
        ranking_identical=ranking,
        survivors_identical=survivors,
        decisions_identical=not flips and candidates and ranking and survivors,
        score_delta=score,
        box_delta=box,
        score_excess=int((delta[4:].astype(np.float64) > SCORE_ATOL).sum()),
        box_excess=int((delta[:4].astype(np.float64) > BOX_ATOL).sum()),
        within_tolerance=score <= SCORE_ATOL and box <= BOX_ATOL,
    )
