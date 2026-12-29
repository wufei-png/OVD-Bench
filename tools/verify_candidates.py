"""Independent replay of the dense and production selection contracts."""

import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import numpy as np
from pycocotools.coco import COCO
from endpoint_case import review
from paired import digest, hashed, table, write_json
from retention import rows
from candidate_replay import CACHE

OUT = Path(__file__).resolve().parents[1] / "results/attribution"
SOURCE = Path("acquisition")


def receipt(meta, logs):
    frozen = {
        name: h
        for h, name in (
            line.split(maxsplit=1)
            for line in (SOURCE / "freeze.sha256").read_text().splitlines()
        )
    }
    for name in (
        "CANDIDATE_PROTOCOL.md",
        "candidate_capture.py",
        "candidate_probe.py",
        "sample.csv",
        "allocation.json",
        "val_nms.so",
        "probe.json",
        "yoloe26-taps.onnx",
        "yoloe26.onnx",
        "yoloe26-80.npy",
    ):
        assert digest(SOURCE / name) == frozen[name]
    assert digest(OUT.parent / "candidates/sample.csv") == frozen["sample.csv"]
    assert (
        digest(OUT.parents[1] / "CANDIDATE_PROTOCOL.md")
        == frozen["CANDIDATE_PROTOCOL.md"]
    )
    profiles = json.loads((SOURCE / "placement.json").read_text())
    assert len(profiles) == 2
    for profile in profiles:
        assert profile["cuda"]["Conv"] == 102 and profile["cuda"]["TopK"] == 2
        assert not {"Conv", "TopK"} & profile["cpu"].keys()
    monitor = [
        line.split(",") for line in (SOURCE / "monitor.log").read_text().splitlines()
    ]
    allocation = json.loads((SOURCE / "allocation.json").read_text())
    assert allocation == json.loads((SOURCE / "final.json").read_text())
    assert allocation["status"]["containerStatuses"][0]["restartCount"] == 0
    device = monitor[0][1].strip()
    assert (
        device
        in allocation["metadata"]["annotations"]["hami.io/vgpu-devices-allocated"]
    )
    assert (
        all(line[1].strip() == device for line in monitor)
        and not (SOURCE / "overlap").exists()
    )
    return dict(
        freeze=meta["seal"],
        complete=digest(SOURCE / "complete.json"),
        monitor=digest(SOURCE / "monitor.log"),
        checks=len(monitor),
        max_sampled_mib=max(int(line[2]) for line in monitor),
        inputs=len(logs),
        calls=sum(x["repeat"] * 2 for x in logs),
        placement=profiles,
        probe=json.loads((SOURCE / "probe.json").read_text()),
    )


def verify(inputs):
    assert digest("audit.npz") == CACHE
    raw = np.load("audit.npz")["raw"]
    meta = json.loads((SOURCE / "complete.json").read_text())
    assert digest(SOURCE / "freeze.sha256") == meta["seal"]
    assert digest(SOURCE / "capture.jsonl") == meta["log"]
    assert digest(SOURCE / "placement.json") == meta["placement"]
    sample = rows("candidates/sample.csv")
    captures = [
        json.loads(line) for line in (SOURCE / "capture.jsonl").read_text().splitlines()
    ]
    evidence = receipt(meta, captures)
    assert [r["repeat"] for r in captures] == [2] * 64 + [1] * 688
    logs = {r["image"]: r for r in captures}
    assert len(sample) == len(captures) == len(logs) == len(meta["dense"]) == 752
    manifest = json.loads((inputs / "manifest.json").read_text())
    checks = []
    for row in sample:
        p, img = int(row["position"]), int(row["image"])
        log = logs[img]
        assert manifest["images"][p]["id"] == img and log["repeat"] == 1 + int(
            row["parity"]
        )
        path = SOURCE / "dense" / f"{img}.npz"
        assert digest(path) == meta["dense"][path.name]
        with np.load(path) as source:
            dense, first, second, ranked = (
                source[k] for k in ("dense", "positions", "pairs", "ranked")
            )
        assert [hashed(x) for x in (raw[p], ranked, dense, first, second)] == log[
            "hashes"
        ]
        scores = dense[4:].T
        best = scores.max(axis=1)
        threshold = np.partition(best, -300)[-300]
        assert (
            set(np.flatnonzero(best > threshold))
            <= set(first)
            <= set(np.flatnonzero(best >= threshold))
        )
        assert len(set(first)) == len(set(second)) == 300
        np.testing.assert_array_equal(best[first], np.sort(best)[-300:][::-1])
        position = first[second // 80]
        label = second % 80
        flat = scores.ravel()
        top = np.argpartition(-flat, 299)[:300]
        np.testing.assert_array_equal(np.sort(flat[top])[::-1], ranked[:, 4])
        np.testing.assert_array_equal(dense[:4, position].T, ranked[:, :4])
        np.testing.assert_array_equal(label, ranked[:, 5])
        np.testing.assert_array_equal(flat[position * 80 + label], ranked[:, 4])
        boundary = ranked[-1, 4]
        tied = np.flatnonzero(flat >= boundary)
        direct = tied[np.argsort(-flat[tied], kind="stable")[:300]]
        pair = position * 80 + label
        assert log["eligible"] == np.sum(flat >= np.float32(0.001))
        assert log["position_ties"] == np.sum(best == threshold)
        assert log["pair_ties"] == np.sum(flat[tied] == boundary)
        assert set(direct[flat[direct] > boundary]) <= set(pair)
        if img == 211674:
            with redirect_stdout(None):
                truth = COCO(str(inputs / "instances_val2017.json"))
                result = list(review(dense, ranked[None], truth, manifest["images"][p]))
            expected = [
                r for r in rows("endpoints/case.csv") if r["source"] == "exported"
            ]
            for desired, actual in zip(expected, result, strict=True):
                for k, v in actual.items():
                    assert desired[k] == ("" if v is None else str(v)), (
                        k,
                        v,
                        desired[k],
                    )
        true_rows = np.sort(np.unique(position, return_index=True)[1])
        proxy = np.sort(np.unique(ranked[:, :4], axis=0, return_index=True)[1])
        checks.append(
            dict(
                image=img,
                first_ties=int(np.sum(best == threshold)),
                pair_ties=len(tied) - np.sum(flat[tied] > boundary),
                canonical_displaced=len(set(pair) - set(direct)),
                canonical_rank_changes=np.sum(pair != direct),
                eligible=log["eligible"],
                proxy_difference=len(set(true_rows) ^ set(proxy)),
            )
        )
    table(OUT / "selection.csv", checks)
    write_json(OUT / "receipt.json", evidence)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
