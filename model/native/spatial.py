"""Plot real attention grids and detections in padded input coordinates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from attention import BLOCKS, inputs, instrument
from postprocess import corners, nms
from verify import preprocess, reference

CASES = dict(
    exact="One row",
    zero="79 zero rows",
    repeat="Repeat person",
    mask_all="Mask all four maxima",
)
CREDIT = "Image 165 · U.S. Army Corps of Engineers Europe District · CC BY 2.0 · flickr.com/photos/europedistrict/6886413159"


def grids(zero, exact):
    for j, i in enumerate(BLOCKS):
        k = 4 * j
        scores, gate, feat = zero[k + 1 : k + 4]
        wins = scores[..., 1:].max(-1) > scores[..., 0]
        if wins.shape != gate.shape or gate.shape[-2:] != feat.shape[-2:]:
            raise ValueError("Unexpected grid layout")
        yield (
            i,
            (
                wins[0].mean(0),
                abs(gate - exact[k + 2])[0].max(0),
                abs(feat - exact[k + 3])[0].max(0),
            ),
        )


def canvas(ax, image, bounds, show):
    ax.set(xlim=(0, 1280), ylim=(1280, 0), aspect="equal", xticks=[], yticks=[])
    ax.set_facecolor("#e3eaf1")
    if show:
        ax.imshow(image, extent=(0, 1280, 1280, 0))
    else:
        ax.add_patch(Rectangle(bounds[:2], *bounds[2:], color="#fcfcfa"))
    for edge in ax.spines.values():
        edge.set_visible(False)


def maps(out, num, data, bounds):
    fig, axes = plt.subplots(3, 4, figsize=(12, 9.8), layout="constrained")
    fig.suptitle(
        f"COCO {num}   /   person   •   zero padding vs. one row",
        weight="bold",
        fontsize=16,
    )
    for r, (title, cmap) in enumerate(
        zip(
            [
                "Fraction of heads\nwon by padding",
                "Max |Δ gate|\nover heads",
                "Max |Δ feature|\nover channels",
            ],
            ["viridis", "magma", "inferno"],
        )
    ):
        upper = 1 if r == 0 else max(float(v[r].max()) for v in data.values())
        for c, (i, values) in enumerate(data.items()):
            ax = axes[r, c]
            field = values[r]
            im = ax.imshow(
                field,
                extent=(0, 1280, 1280, 0),
                interpolation="nearest",
                cmap=cmap,
                vmin=0,
                vmax=upper,
            )
            ax.add_patch(
                Rectangle(
                    bounds[:2], *bounds[2:], fill=False, lw=0.8, ls="--", ec="white"
                )
            )
            ax.set(xticks=[], yticks=[])
            if r == 0:
                ax.set_title(
                    f"Block {i}   /   {field.shape[1]} × {field.shape[0]}", fontsize=11
                )
            if c == 0:
                ax.set_ylabel(title, fontsize=10)
        fig.colorbar(im, ax=axes[r, :], shrink=0.75)
    fig.supxlabel(
        "Dashed border = resized image inside the 1280² input. Each row shares a linear scale. Grids show activations, not box locations.",
        fontsize=10,
    )
    fig.savefig(out / f"maps-{num}.png", dpi=145)
    plt.close(fig)


def boxes(out, num, image, bounds, outputs, show):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10.8), layout="constrained")
    fig.suptitle(
        f"COCO {num}   /   person after NMS   •   1280² input",
        weight="bold",
        fontsize=15,
    )
    for ax, (key, label) in zip(axes.flat, CASES.items()):
        canvas(ax, image, bounds, show)
        rows = outputs[key]
        color = "#ffc147" if key == "zero" else "#1af0db"
        ax.set_title(f"{label}    /    {len(rows)} kept", weight="bold", fontsize=11)
        for row, (x, y, x2, y2) in zip(rows, corners(rows)):
            for lw, edge in [(3.5, "#132839"), (1.8, color)]:
                ax.add_patch(
                    Rectangle((x, y), x2 - x, y2 - y, fill=False, lw=lw, ec=edge)
                )
        ax.set_xlabel(
            "     ".join(f"{int(row[0])}  {row[2]:.3f}" for row in rows), fontsize=9
        )
    fig.supxlabel(
        "Labels below each panel give location ID and score, in confidence order.\n"
        + (
            CREDIT
            if show and num == 165
            else "Gray bands show letterbox padding."
            if not show
            else "Local preview"
        ),
        fontsize=9,
    )
    fig.savefig(out / f"boxes-{num}.png", dpi=145)
    plt.close(fig)


def main(base, images, out, local):
    out.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(
        instrument(onnx.load(base / "world.onnx")),
        options,
        providers=["CPUExecutionProvider"],
    )
    text = np.load(base / "world.npy")
    for num in [42, 165]:
        path = images / f"{num:012d}.jpg"
        image = np.ascontiguousarray(preprocess(path))
        with Image.open(path) as orig:
            w, h = [round(1280 * x / max(orig.size)) for x in orig.size]
        bounds = [(1280 - w) // 2, (1280 - h) // 2, w, h]
        outputs = {}
        record = dict(content_xywh=bounds, blocks={}, cases={})
        for mode in CASES:
            raw, *trace = session.run(None, dict(images=image, **inputs(text, mode)))
            if mode == "exact":
                baseline = trace
                raw = np.pad(raw, ((0, 0), (0, 79), (0, 0)))
            if mode == "zero":
                data = dict(grids(trace, baseline))
                maps(out, num, data, bounds)
                for i, (wins, gate, feat) in data.items():
                    record["blocks"][i] = dict(
                        grid=list(wins.shape),
                        win_fraction=float(wins.mean()),
                        peak_gate=float(gate.max()),
                        peak_feature=float(feat.max()),
                    )
            rows = reference(raw, 1)
            outputs[mode] = nms(rows)
            record["cases"][mode] = dict(before=len(rows), kept=outputs[mode].tolist())
            # Follow the same pre-NMS locations even when they fall below threshold.
            tracked = [32895, 32934] if num == 42 else [33015, 33016, 33120]
            record["cases"][mode]["person_scores"] = {
                str(j): float(raw[0, 4, j]) for j in tracked
            }
        boxes(
            out, num, image[0].transpose(1, 2, 0), bounds, outputs, num == 165 or local
        )
        (out / f"case-{num}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".work/open"))
    parser.add_argument("--images", type=Path, default=Path(".work/80/images"))
    parser.add_argument("--out", type=Path, default=Path(".work/open/spatial"))
    parser.add_argument(
        "--local-photo",
        action="store_true",
        help="Include the photo for image 42 for private inspection",
    )
    args = parser.parse_args()
    main(args.base, args.images, args.out, args.local_photo)
