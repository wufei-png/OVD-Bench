"""Validate the independent runs and plot the person-only ablations."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLOCKS = (12, 15, 18, 21)
NAMES = {
    "zero": "Zero embeddings",
    **{f"mask_{i}": f"Mask only {i}" for i in BLOCKS},
    "mask_all": "Mask all four",
    "repeat": "Repeat person",
    "zero_logits": "Set inactive logits to 0",
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(folder):
    rows = read(folder / "attention.csv")
    pairs = read(folder / "boxes.csv")
    grouped = {key: [] for key in ["exact", *NAMES]}
    images = {r["image"] for r in pairs}
    if len(images) != 128 or len(pairs) != 128:
        raise ValueError("Expected one independent box comparison per image")
    for row in rows:
        grouped[row["case"]].append(row)
    for key, values in grouped.items():
        if len(values) != 128 or {r["image"] for r in values} != images:
            raise ValueError(f"Incomplete or duplicated cases for {key}")
    plain = {r["image"]: r for r in pairs}
    for row in grouped["zero"]:
        other = plain[row["image"]]
        if any(
            row[key] != other[key]
            for key in ("before_diff", "after_diff", "score_delta", "box_delta")
        ):
            raise ValueError(f"Check graph instrumentation on {row['image']}")
    counts = {}
    for key, values in grouped.items():
        counts[key] = {
            "before": sum(int(r["before_diff"]) > 0 for r in values),
            "after": sum(int(r["after_diff"]) > 0 for r in values),
            "max_score_delta": max(float(r["score_delta"]) for r in values),
            "max_coordinate_delta": max(float(r["box_delta"]) for r in values),
        }
    original = {r["image"] for r in grouped["zero"] if int(r["after_diff"])}
    for i in BLOCKS:
        key = f"mask_{i}"
        changed = {r["image"] for r in grouped[key] if int(r["after_diff"])}
        counts[key].update(
            restored=len(original - changed), introduced=len(changed - original)
        )
    layers = {}
    for i in BLOCKS:
        prefix = f"b{i}_"
        zero = grouped["zero"]
        wins = sum(int(r[prefix + "pad_wins"]) for r in zero)
        total = sum(int(r[prefix + "slots"]) for r in zero)
        layers[i] = dict(
            wins=wins,
            total=total,
            percent=round(100 * wins / total, 4),
            projection_norm=float(zero[0][prefix + "bias_norm"]),
            max_gate_delta=max(float(r[prefix + "gate_delta"]) for r in zero),
            max_feature_delta=max(float(r[prefix + "feature_delta"]) for r in zero),
        )
    boxes = dict(
        exact=0,
        zero=0,
        matches=0,
        unmatched_images=0,
        changed_count=0,
        changed_ids_all_matched=0,
        same_ids_unmatched=0,
    )
    for row in pairs:
        a, b, hits = [
            int(row[k]) for k in ("exact_count", "zero_count", "iou50_matches")
        ]
        if not 0 <= hits <= min(a, b):
            raise ValueError(row)
        diff = int(row["after_diff"]) > 0
        good = a == b == hits
        boxes["exact"] += a
        boxes["zero"] += b
        boxes["matches"] += hits
        boxes["unmatched_images"] += int(not good)
        boxes["changed_count"] += int(a != b)
        boxes["changed_ids_all_matched"] += int(diff and good)
        boxes["same_ids_unmatched"] += int(not diff and not good)
    prior = Path(__file__).resolve().parents[1] / "results/open/world-padding.csv"
    old = {(r["image"], r["pad"]): r for r in read(prior) if r["k"] == "1"}
    comparison = {}
    for kind in ("zero", "repeat"):
        comparison[kind] = {
            f: sum(
                (int(r[f]) == 0) != bool(int(old[r["image"], kind][other]))
                for r in grouped[kind]
            )
            for f, other in [
                ("before_diff", "candidate_ids_match"),
                ("after_diff", "post_nms_ids_match"),
            ]
        }
    return dict(
        cases=counts, blocks=layers, boxes=boxes, disagreement_with_t4=comparison
    )


def plot(data, folder):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    fig.suptitle(
        "YOLOv8s-worldv2   /   person   ·   128 images   ·   CPU FP32", weight="bold"
    )
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis()
    values = [data["blocks"][i]["percent"] for i in BLOCKS]
    bars = a.barh([f"Block {i}" for i in BLOCKS], values, height=0.58, color="#287083")
    a.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=4)
    a.set(
        title="Where did a padded row win?",
        xlabel="Strict wins across attention heads and pixels (%)",
        xlim=(0, 112),
    )
    changed = [data["cases"][k]["after"] for k in NAMES]
    bars = b.barh(
        list(NAMES.values()),
        changed,
        color=["#b65a23"] + ["#677e96"] * 4 + ["#008473"] * 2 + ["#b65a23"],
        height=0.6,
    )
    b.bar_label(bars, padding=4)
    b.set(
        title="Which interventions restored the IDs?",
        xlabel="Images with different post-NMS IDs vs. exact K = 1",
        xlim=(0, max(changed) * 1.17),
    )
    fig.savefig(folder / "attention.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report = summarize(root)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, root)
