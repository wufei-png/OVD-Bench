"""CPU topology selection and per-window interference accounting on the host."""
import os
from pathlib import Path
import time


def ticks():
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields[0].startswith("cpu") and fields[0][3:].isdigit():
            result[int(fields[0][3:])] = list(map(int, fields[1:9]))
    return result


def busy(before, after, cpus):
    return sum(sum(after[c]) - sum(before[c]) - after[c][3] + before[c][3]
               - after[c][4] + before[c][4] for c in cpus)


def topology():
    groups = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        cpu = int(path.name[3:])
        if cpu not in ticks():
            continue
        nodes = list(path.glob("node[0-9]*"))
        if len(nodes) != 1:
            raise ValueError("CPU NUMA topology")
        node = int(nodes[0].name[4:])
        core = tuple((path/"topology"/n).read_text().strip()
                     for n in ("physical_package_id", "core_id"))
        groups.setdefault((node, *core), []).append(cpu)
    return {k: sorted(v) for k, v in groups.items()}


def choose(allowed, node=None):
    # Fixed three windows, no retry or choice based on benchmark timings.
    groups = [v for k, v in topology().items() if (node is None or k[0] == node)
              and set(v) <= allowed and not set(v) & {0, 1, 2, 64, 65, 66}]
    samples = {tuple(g): [] for g in groups}
    before = ticks()
    for _ in range(3):
        start = time.monotonic()
        time.sleep(2)
        after = ticks()
        seconds = time.monotonic() - start
        for g in samples:
            samples[g].append(busy(before, after, g) / (seconds * os.sysconf("SC_CLK_TCK") * len(g)))
        before = after
    ranked = sorted(samples, key=lambda g: (max(samples[g]), sum(samples[g]), g))
    # Reject sustained majority occupancy; this is availability, not a latency gate.
    eligible = [g for g in ranked if sum(v >= .5 for v in samples[g]) < 2]
    return eligible[:4], {",".join(map(str, g)): v for g, v in samples.items()}


def process_cpu(pid):
    root = Path("/proc")/str(pid)
    path = next(line.split(":", 2)[2] for line in (root/"cgroup").read_text().splitlines()
                if "cpuacct" in line.split(":")[1].split(","))
    group = Path("/sys/fs/cgroup/cpu,cpuacct")/path.lstrip("/")
    usage = list(map(int, (group/"cpuacct.usage_percpu").read_text().split()))
    throttle = {}
    for parent in (group, *group.parents):
        if parent == Path("/sys/fs/cgroup"):
            break
        stat = parent/"cpu.stat"
        if stat.exists():
            throttle[str(parent)] = int(dict(line.split() for line in stat.read_text().splitlines())["throttled_time"])
    waits = {}
    for thread in (root/"task").iterdir():
        try:
            waits[thread.name] = int((thread/"schedstat").read_text().split()[1])
        except FileNotFoundError:
            continue
    return dict(group=path, usage=usage, throttle=throttle, waits=waits)


def interference(prior, current, groups, hz):
    if not prior or len(prior["tasks"]) != 1 or len(current["tasks"]) != 1:
        return None
    a, b = prior["tasks"][0], current["tasks"][0]
    if a[0] != b[0] or "own_cpu" not in prior or "own_cpu" not in current:
        return None
    x, y = prior["own_cpu"], current["own_cpu"]
    if x["group"] != y["group"]:
        return None
    seconds = current["ts"] - prior["ts"]
    cpus = [c for g in groups for c in g]
    before = dict(zip(cpus, prior["cpu"]))
    after = dict(zip(cpus, current["cpu"]))
    external = []
    for g in groups:
        own = sum(y["usage"][c]-x["usage"][c] for c in g)/1e9
        external.append(max(0, busy(before, after, g)/hz-own)/(seconds*len(g)))
    wait = max((y["waits"][t]-x["waits"][t] for t in y["waits"].keys() & x["waits"].keys()), default=0)/1e9/seconds
    throttle = any(y["throttle"][k]>x["throttle"][k] for k in x["throttle"].keys() & y["throttle"].keys())
    return dict(external=external, wait=wait, throttle=throttle)
