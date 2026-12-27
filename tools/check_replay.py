"""Check that each published archive still has a reachable, matching replay tree."""

import hashlib
import json
import subprocess
from pathlib import Path

PAIRED = "f4fa2c5ba5c9136c759f8ae40ddcd4d3e5cccc13"
ENDPOINT = "2b18e3192bfcc177479e978408d1e996e9656aa7"
PADDING = "6c0e309505b01e9b3e47bcb1911641a5f2f29d3c"


def git(*args):
    return subprocess.check_output(["git", *args])


def published(revision, name):
    path = Path("results") / name
    content = git("cat-file", "blob", f"{revision}:{path}")
    if content != path.read_bytes():
        raise ValueError(f"Published identity changed: {path}")
    return content


def check(name, replay, sources=None):
    identity = json.loads(published(replay, name))
    freeze = identity["revision"]
    git("merge-base", "--is-ancestor", freeze, replay)
    git("merge-base", "--is-ancestor", replay, "HEAD")
    if sources is None:
        sources = identity["sources"]
    for path in sources:
        data = git("cat-file", "blob", f"{freeze}:{path}")
        if (
            isinstance(sources, dict)
            and hashlib.sha256(data).hexdigest() != sources[path]
        ):
            raise ValueError(f"Frozen source digest changed: {path}")
        if data != git("cat-file", "blob", f"{replay}:{path}"):
            raise ValueError(f"Replay source changed: {replay}:{path}")
    print(name, freeze[:12], "->", replay[:12], len(sources), "sources")


if __name__ == "__main__":
    check("paired/identity.json", PAIRED)
    check("paired/identity.json", PADDING)
    inputs = published(ENDPOINT, "endpoints/inputs.sha256").decode().splitlines()
    check(
        "endpoints/provenance.json",
        ENDPOINT,
        {
            path: sha
            for sha, path in (line.split() for line in inputs)
            if path.startswith("model/") or path.endswith(".md")
        },
    )
    check("invariance/identity.json", PADDING)
    check(
        "blank/evidence.json",
        PADDING,
        (
            "EMPTY.md",
            "tools/blank_run.py",
            "tools/blank_report.py",
            "tools/empty_replay.py",
        ),
    )
    check(
        "blank-full/evidence.json",
        PADDING,
        (
            "BLANK_PROTOCOL.md",
            "tools/blank_extend.py",
            "tools/blank_rules.py",
            "tools/blank_run.py",
        ),
    )
