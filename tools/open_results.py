"""Summarize the open-vocabulary runs in the current working directory."""

from collections import defaultdict
import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import numpy as np

TAGS = ("world", "yoloe")
COUNTS = (1, 5, 20, 40, 80)


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(section):
    dest = Path(section + "-summary.csv")
    result = []
    for tag in TAGS:
        rows = table(f"{tag}-{section}.csv")
        samples = 128 if section in ("precision", "ort") else 32
        groups = defaultdict(dict)
        for row in rows:
            t = float(row["us"])
            group = groups[int(row["k"]), row["variant"]]
            item = (row["sample"], int(row["round"]))
            if not isfinite(t) or t <= 0 or item in group or item[1] not in (0, 1):
                raise ValueError(row)
            group[item] = t
        for k in COUNTS:
            choices = {
                "precision": ["ort32", "ort16", "trt16"],
                "ort": ["ort32", "ort16"],
                "deployment": ["dynamic", "exact", "padded"]
                + (["frozen", "fold"] if k in (5, 80) else []),
                "profiles": ["opt5", "opt80"],
            }[section]
            reference = groups[k, choices[0]]
            for choice in choices:
                current = groups[k, choice]
                if len(current) != samples * 2 or current.keys() != reference.keys():
                    raise ValueError(f"Incomplete {tag} {k} {choice}")
                times = sorted(current.values())
                result.append(
                    [
                        tag,
                        k,
                        choice,
                        len(times),
                        round(median(times) / 1000, 4),
                        round(times[ceil(0.95 * len(times)) - 1] / 1000, 4),
                        sum(t < reference[i] for i, t in current.items()),
                    ]
                )
    with dest.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["model", "k", "variant", "runs", "p50_ms", "p95_ms", "wins_vs_first"]
        )
        writer.writerows(result)
    return result


def prediction_changes(section):
    baseline = "dynamic" if section == "deployment" else "opt5"
    with open(section + "-changes.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "k",
                "variant",
                "images",
                "same_ordered_ids",
                "exact",
                "max_score_change_on_shared_ids",
            ]
        )
        for tag in TAGS:
            for k in COUNTS:
                with np.load(f"{tag}-{section}-{k}.npz") as values:
                    names = sorted({n.split("_")[0] for n in values.files})
                    for name in names:
                        if name == baseline:
                            continue
                        same = exact = 0
                        diffs = [0.0]
                        keys = [x for x in values.files if x.startswith(baseline + "_")]
                        for key in keys:
                            a, b = values[key], values[key.replace(baseline, name, 1)]
                            same += int(np.array_equal(a[:, :2], b[:, :2]))
                            exact += int(np.array_equal(a, b))
                            scores = {tuple(x[:2]): x[2] for x in a}
                            diffs.extend(
                                abs(x[2] - scores[tuple(x[:2])])
                                for x in b
                                if tuple(x[:2]) in scores
                            )
                        writer.writerow(
                            [tag, k, name, len(keys), same, exact, max(diffs)]
                        )


def plot(rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, backend in zip(axes, ("ort32", "ort16", "trt16")):
        for tag, label, color in zip(
            TAGS, ("YOLO-World", "YOLOE"), ("#244c80", "#008675")
        ):
            values = [r for r in rows if r[0] == tag and r[2] == backend]
            y = [r[4] for r in values]
            ax.plot(COUNTS, y, "o-", lw=2, color=color, label=label)
            for x, v in zip(COUNTS, y):
                if x in (1, 80):
                    ax.annotate(
                        f"{v:.1f}",
                        (x, v),
                        xytext=(0, 9 if tag == "world" else -16),
                        textcoords="offset points",
                        ha="center",
                        color=color,
                    )
        ax.set_xticks(COUNTS)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set(
            xlim=(-5, 86),
            ylim=(0, max(r[4] for r in rows) * 1.2),
            xlabel="Runtime classes",
        )
    for ax, title in zip(axes, ("ORT FP32", "ORT mixed FP16", "TensorRT FP16 enabled")):
        ax.set_title(title, fontsize=12, weight="bold")
    axes[0].set_ylabel("Median detector + filter latency (ms)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Dynamic vocabulary on T4   /   1280 px, batch 1, COCO128", weight="bold"
    )
    fig.tight_layout(pad=1.7)
    fig.savefig("dynamic.png", dpi=145)


def summarize_pairs():
    rows = table("paired.csv")
    assert len(rows) == 1920
    with open("paired-summary.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "backend",
                "k",
                "world_p50_ms",
                "yoloe_p50_ms",
                "world_p95_ms",
                "yoloe_p95_ms",
                "yoloe_wins",
                "pairs",
            ]
        )
        for backend in ["ort32", "ort16", "trt16"]:
            for k in (1, 5, 20, 40, 80):
                data = defaultdict(dict)
                for row in rows:
                    if row["variant"] != backend or int(row["k"]) != k:
                        continue
                    data[row["model"]][(row["sample"], row["round"])] = (
                        float(row["us"]) / 1000
                    )
                a, b = data["world"], data["yoloe"]
                assert len(a) == len(b) == 64 and a.keys() == b.keys()
                writer.writerow(
                    [
                        backend,
                        k,
                        round(median(a.values()), 3),
                        round(median(b.values()), 3),
                        round(sorted(a.values())[60], 3),
                        round(sorted(b.values())[60], 3),
                        sum(b[x] < a[x] for x in a),
                        64,
                    ]
                )


def padding():
    with open("padding-summary.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "model",
                "k",
                "padding",
                "images",
                "same_before",
                "same_after",
                "max_delta",
            ]
        )
        for model in ("world", "yoloe"):
            rows = table(model + "-padding.csv")
            assert len(rows) == 1280
            for k in (1, 5, 20, 40, 80):
                for method in ("zero", "repeat"):
                    group = [r for r in rows if int(r["k"]) == k and r["pad"] == method]
                    assert len(set(x["image"] for x in group)) == 128
                    w.writerow(
                        [
                            model,
                            k,
                            method,
                            len(group),
                            sum(int(r["candidate_ids_match"]) for r in group),
                            sum(int(r["post_nms_ids_match"]) for r in group),
                            max(float(r["max_shared_score_change"]) for r in group),
                        ]
                    )


if __name__ == "__main__":
    for section in ("ort", "precision", "deployment", "profiles"):
        if all(Path(f"{t}-{section}.csv").exists() for t in TAGS):
            result = summarize(section)
            if section == "precision":
                plot(result)
            if section in ("deployment", "profiles"):
                prediction_changes(section)
    if Path("paired.csv").exists():
        summarize_pairs()
    if all(Path(f"{tag}-padding.csv").exists() for tag in TAGS):
        padding()
