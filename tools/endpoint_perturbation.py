"""Compare matching requests and repeats across the three path02 phases."""
import json
import sys
from pathlib import Path

import numpy as np
from endpoint_path import TAGS, analyze


def read(folder):
    analyze(folder)
    rows = [json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()]
    return [r for r in rows if r["slot"] >= 0]


def compare(aa, host, gpu):
    output = {}
    for tag in TAGS:
        repeats = []
        for repeat in range(2):
            def matrix(rows):
                return np.array([r["ns"] for r in rows if r["tag"] == tag
                                 and r["repeat"] == repeat]).reshape(-1, 80) / 1e6
            a, h, g = map(matrix, (aa, host, gpu))
            # A/A log is block-interleaved; percentile pools both arms per cycle.
            base = np.percentile(a.reshape(3, 160), 95, axis=1)
            hp, gp = np.percentile(h, 95), np.percentile(g, 95)
            repeats.append(dict(aa_p95=base.tolist(), host_p95=hp, gpu_p95=gp,
                                host_shift=hp-float(np.median(base)), gpu_shift=gp-hp,
                                gpu_host_paired_p50=float(np.median(g-h))))
        output[tag] = repeats
    return output


if __name__ == "__main__":
    print(json.dumps(compare(*(read(Path(p)) for p in sys.argv[1:])), indent=2))
