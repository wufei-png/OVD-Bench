"""Replay independent image outputs as one batch and verify every ordered row."""

import argparse
from pathlib import Path

import numpy as np

from compare import gpu
from path_b import Filter, MAX_BATCH, SHAPE
from postprocess import nms
from verify import reference
from vocabulary import K


def edge_batch(active, threshold):
    raw = np.zeros((MAX_BATCH, *SHAPE[1:]), np.float32)
    raw[:, :4] = np.array([100, 100, 10, 10], np.float32)[:, None]
    raw[:, 0] += np.arange(MAX_BATCH)[:, None]
    raw[:, 4 + active :] = 1
    cutoff = np.float32(threshold)
    raw[0, 4, 0] = np.nextafter(cutoff, np.float32(0))
    raw[0, [4, 3 + active], 1] = cutoff
    raw[0, 3 + active, -1] = np.nextafter(cutoff, np.float32(1))
    raw[2, 3 + active] = cutoff
    raw[3, 4, [0, 128, 33599]] = cutoff
    raw[4:, 4:] = raw[3::-1, 4:]
    return raw


def check_batch(workspace, raw, active, threshold, capacity):
    value = gpu(raw[:, : 4 + capacity])
    results = workspace.select_batch(value, active, threshold)
    for image, actual in zip(raw, results, strict=True):
        expected = reference(image[None], active, threshold)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(nms(actual), nms(expected))


def check_edges(workspace):
    checked = 0
    for active in (1, 7, 72, 80):
        for threshold in (0.05, 0.15, 0.5):
            raw = edge_batch(active, threshold)
            for capacity in sorted({active, 80}):
                for batch in (8, 1, 4, 3, 2, 7, 5, 6):
                    check_batch(workspace, raw[:batch], active, threshold, capacity)
                    checked += 1
    print(f"{checked} synthetic batches matched NumPy and per-image NMS")


def check_files(workspace, folder):
    files = sorted(folder.glob("*.bin"))
    if not files:
        raise ValueError("Expected raw FP32 detector outputs")
    for start in range(0, len(files), MAX_BATCH):
        raw = np.stack(
            [
                np.fromfile(path, np.float32).reshape(SHAPE[1:])
                for path in files[start : start + MAX_BATCH]
            ]
        )
        check_batch(workspace, raw, K, 0.15, 80)
    print(f"{len(files)} saved images matched NumPy and per-image NMS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    with Filter() as workspace:
        check_edges(workspace)
        if args.raw:
            check_files(workspace, args.raw)
