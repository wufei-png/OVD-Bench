import csv
import statistics as st
import math
import sys
from collections import defaultdict


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def p95(items):
    return sorted(items)[math.ceil(0.95 * len(items)) - 1]


def write(name, columns, data):
    with open(name + ".csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(data)


for name in sys.argv[1:]:
    if name == "study":
        rows = read(name)
        groups = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            key = (
                r["case"],
                int(r["k"]),
                r["sample"] if r["case"] == "synthetic" else "all",
            )
            pair = (r["sample"], r["round"])
            group = groups[key][r["mode"]]
            assert pair not in group
            group[pair] = r
        assert len(groups) == 42
        table = []
        for (key, k, n), modes in sorted(groups.items()):
            cpu, gpu = modes["contiguous"], modes["mapped"]
            assert len(cpu) == len(gpu) == (12 if key == "synthetic" else 256)
            for i, r in cpu.items():
                assert int(r["payload"]) == 11289600 and int(
                    gpu[i]["payload"]
                ) == 4 + 28 * int(r["candidates"])
                assert r["candidates"] == gpu[i]["candidates"]
            t = [float(r["us"]) for r in cpu.values()]
            u = [float(gpu[i]["us"]) for i in cpu]
            table.append(
                [
                    key,
                    k,
                    n,
                    len(t),
                    st.median(int(r["candidates"]) for r in cpu.values()),
                    st.median(int(r["payload"]) for r in gpu.values()),
                    round(st.median(t), 3),
                    p95(t),
                    round(st.median(u), 3),
                    p95(u),
                    round(st.median(t) / st.median(u), 3),
                    sum(a > b for a, b in zip(t, u)),
                ]
            )
        write(
            "scan-summary",
            "case,k,density,pairs,candidates_p50,bytes_p50,cpu_p50_us,cpu_p95_us,gpu_p50_us,gpu_p95_us,ratio,gpu_wins".split(
                ","
            ),
            table,
        )
    else:
        groups = defaultdict(dict)
        for row in read(name):
            vals = groups[row["variant"]]
            idx = (row["sample"], row["round"])
            assert idx not in vals
            vals[idx] = float(row["us"])
        for key, values in groups.items():
            assert len(values) == 256 and len(set(i[0] for i in values)) == 128
            print(
                name,
                key,
                round(st.median(values.values()) / 1000, 4),
                round(p95(values.values()) / 1000, 4),
            )
