"""Plot local CSVs and draw detections in original image coordinates."""

from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from postprocess import nms, corners
from vocabulary import IDS, LABELS, K

KEYS = ["ort32", "ort16", "trt16"]
TITLES = ["ORT FP32", "ORT FP16", "TensorRT"]
COLORS = ["#27466e", "#138779", "#dd642c"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": "#172942",
        "axes.labelcolor": "#27466e",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "figure.dpi": 130,
    }
)
OUT = Path("report")


def annotate(fig, ax, image, rows, title):
    w, h = image.size
    dw, dh = [round(n * 1280 / max(w, h)) for n in (w, h)]
    ax.imshow(image)
    ax.axis("off")
    noun = "box" if len(rows) == 1 else "boxes"
    ax.set_title(f"{title}   /   {len(rows)} {noun}", loc="left")
    found = []
    for box, row in zip(corners(rows), rows):
        index = int(row[1])
        b = (box - [((1280 - dw) // 2), ((1280 - dh) // 2)] * 2) * (
            [w / dw, h / dh] * 2
        )
        l, t, r, bottom = np.clip(b, 0, [w, h] * 2)
        color = ["#035cba", "#cf4108", "#096746", "#8437ac"][IDS[index] % 4]
        ax.add_patch(
            Rectangle((l, t), r - l, bottom - t, fill=False, edgecolor=color, lw=1.65)
        )
        ax.text(
            l,
            t,
            f"{LABELS[index]} {row[2]:.2f}",
            color="white",
            fontsize=7,
            va="top",
            bbox=dict(facecolor=color, edgecolor="none", pad=1),
            clip_on=True,
        )
        found.append(
            dict(
                label=LABELS[index],
                coco_index=IDS[index],
                score=float(row[2]),
                xyxy=[float(v) for v in (l, t, r, bottom)],
            )
        )
    ax.set(xlim=(0, w), ylim=(h, 0))
    return found


def demo(name, paths):
    from backends import backend
    from compare import gpu
    from path_b import Filter
    from pipeline import run
    from verify import preprocess

    paths = paths or [Path("images/000000000009.jpg")]
    paths = [f for p in paths for f in (sorted(p.glob("*.jpg")) if p.is_dir() else [p])]
    if not paths:
        raise ValueError("No images found")
    folder = Path("demo") / name
    folder.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        workspace = stack.enter_context(Filter())
        image = gpu(preprocess(paths[0]))
        model = backend(name, image, stack)
        for i, (p, rows) in enumerate(
            zip(paths, run(paths, image, model, workspace, 2), strict=True)
        ):
            fig, ax = plt.subplots(figsize=(10, 8))
            with Image.open(p) as im:
                items = annotate(fig, ax, im.convert("RGB"), rows, name)
            dest = folder / f"{i:04d}-{p.stem}"
            fig.savefig(str(dest) + ".jpg", bbox_inches="tight")
            plt.close(fig)
            Path(str(dest) + ".json").write_text(
                json.dumps(dict(image=p.name, detections=items), indent=2)
            )
            print(dest, len(items))


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout(pad=2)
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight")
    plt.close(fig)


def examples():
    for name in ("agreement", "difference"):
        for ext in (".txt", ".png"):
            (OUT / (name + ext)).unlink(missing_ok=True)
    with np.load("candidates.npz") as data:
        samples = sorted({key.split("_")[1] for key in data.files})
        options = []
        credits = json.loads(Path(__file__).with_name("credits.json").read_text())
        for s in samples:
            if s not in credits:
                continue
            arrays = [nms(data[k + "_" + s]) for k in KEYS]
            counts = [Counter(a[:, 1]) for a in arrays]
            if 1 <= len(arrays[0]) <= 10:
                delta = max(
                    sum((c - counts[0]).values()) + sum((counts[0] - c).values())
                    for c in counts
                )
                same = all(
                    set(map(tuple, a[:, :2])) == set(map(tuple, arrays[0][:, :2]))
                    for a in arrays
                )
                options.append((s, arrays, delta, same))
        if not options:
            return
        for tag, subset in [
            ("agreement", [x for x in options if x[3]]),
            ("difference", sorted([x for x in options if x[2]], key=lambda x: -x[2])),
        ]:
            if not subset:
                continue
            s, arrays, _, _ = subset[0]
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            with Image.open("images/" + s + ".jpg") as im:
                for ax, a, title in zip(axes, arrays, TITLES):
                    annotate(fig, ax, im.convert("RGB"), a, title)
            fig.suptitle(
                f"COCO128   /   {s}     •     {tag}     •     score ≥ 0.15", fontsize=14
            )
            save(fig, tag)
            author, url, title = credits[s]
            (OUT / (tag + ".txt")).write_text(
                f"{s} • {title} by {author} • {url} • CC BY 2.0 https://creativecommons.org/licenses/by/2.0/ • Resized, annotated and arranged side by side."
            )


def report():
    OUT.mkdir(exist_ok=True)
    summary = [f"# Local report for {K} prompts", "", ", ".join(LABELS), ""]
    latency = read("latency")
    throughput = read("throughput")
    metrics = {r["variant"]: r for r in read("quality")}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for k, title, color in zip(KEYS, TITLES, COLORS):
        x = sorted(float(r["us"]) / 1000 for r in latency if r["variant"] == k)
        if len(x) != 256:
            raise ValueError("Incomplete timing data")
        p95 = x[int(np.ceil(0.95 * len(x))) - 1]
        axes[0, 0].step(
            x, np.arange(1, len(x) + 1) / len(x), color=color, label=title, lw=2
        )
        rate = []
        for w in ("0", "2", "4"):
            runs = [r for r in throughput if r["backend"] == k and r["workers"] == w]
            if len(runs) != 2:
                raise ValueError("Incomplete pipeline data")
            rate.append(
                sum(int(r["images"]) for r in runs)
                / sum(float(r["seconds"]) for r in runs)
            )
        axes[0, 1].plot(
            ["Serial", "2 workers", "4 workers"], rate, "o-", color=color, lw=2
        )
        ap = float(metrics[k]["ap"])
        axes[1, 1].bar(title, ap, color=color, width=0.6)
        axes[1, 1].text(title, ap + 0.2, f"{ap:.3f}", ha="center")
        summary.append(
            f"**{title}**   P50 {np.median(x):.3f} ms · P95 {p95:.3f} ms · four workers {rate[-1]:.2f} images/s · AP {ap:.3f}\n"
        )
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set(
        title="Detector and filter", xlabel="Latency (ms)", ylabel="Cumulative fraction"
    )
    axes[0, 1].set(title="JPEG through NMS", ylabel="Images per second", ylim=(0, None))
    axes[1, 1].set(
        title="Thresholded subset AP",
        ylim=(0, max(float(m["ap"]) for m in metrics.values()) * 1.15 + 1),
    )
    rows = read("stages")
    for mode in ["contiguous", "allocate", "reuse", "mapped", "orig", "v1", "v11"]:
        t = np.median([float(r["us"]) for r in rows if r["variant"] == mode])
        axes[1, 0].barh(mode, t, color=COLORS[1])
        axes[1, 0].text(t, mode, f" {t:.0f}", va="center")
    axes[1, 0].set(
        title="Standalone filter",
        xlabel="Median (µs)",
        xlim=(0, axes[1, 0].get_xlim()[1] * 1.12),
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    save(fig, "performance")
    summary.append("![Performance](performance.png)")
    if Path("study.csv").exists():
        study = read("study")
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        counts = sorted(set(int(r["k"]) for r in study))

        def series(case, mode, key, sample=None):
            return [
                np.median(
                    [
                        float(r[key])
                        for r in study
                        if int(r["k"]) == k
                        and r["case"] == case
                        and r["mode"] == mode
                        and (sample is None or r["sample"] == sample)
                    ]
                )
                for k in counts
            ]

        for mode, c in zip(("contiguous", "mapped"), COLORS):
            axes[0, 0].plot(
                counts, series("filter", mode, "us"), "o-", label=mode, color=c
            )
            axes[0, 1].plot(
                counts,
                np.array(series("integrated", mode, "us")) / 1000,
                "o-",
                label=mode,
                color=c,
            )
        axes[0, 0].set(title="Filter only · median µs", yscale="log")
        axes[0, 1].set(title="Detector + filter · median ms")
        axes[1, 0].bar(
            list(map(str, counts)),
            series("filter", "mapped", "payload"),
            color=COLORS[1],
        )
        axes[1, 0].set(title="Mapped payload · median bytes")
        for density, c in zip(["0", "512", "8192", "33600"], COLORS + ["#934585"]):
            axes[1, 1].plot(
                counts,
                np.array(series("synthetic", "contiguous", "us", density))
                / series("synthetic", "mapped", "us", density),
                ".-",
                label=density,
                color=c,
            )
        axes[1, 1].axhline(1, color="grey", ls=":")
        axes[1, 1].set(title="CPU / GPU time at fixed survivor counts", yscale="log")
        for ax in axes.flat:
            ax.set_xlabel("Active score rows (fixed 80-slot model)")
            ax.grid(axis="y", alpha=0.18)
            if ax != axes[1, 0]:
                ax.set_xticks(counts)
                ax.legend(frameon=False, ncol=2)
        save(fig, "prompts")
        summary.append("![Prompts](prompts.png)")
    examples()
    for name in ("agreement", "difference"):
        if (OUT / (name + ".png")).exists():
            summary.extend(
                [f"![{name}]({name}.png)", (OUT / (name + ".txt")).read_text()]
            )
    (OUT / "README.md").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "demo":
        demo(sys.argv[2], list(map(Path, sys.argv[3:])))
    else:
        report()
