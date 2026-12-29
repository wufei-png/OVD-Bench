"""Check that each published archive still has a reachable, matching replay tree."""

import hashlib
import json
import subprocess
from pathlib import Path

PAIRED = "f4fa2c5ba5c9136c759f8ae40ddcd4d3e5cccc13"
ENDPOINT = "2b18e3192bfcc177479e978408d1e996e9656aa7"
PADDING = "6c0e309505b01e9b3e47bcb1911641a5f2f29d3c"
BOUNDARY = "c8139788911a259aea418374a7d278c4e2a9d077"
ATTRIBUTION = "c2b84cadd465217cc2d0ab240b58da1439172cd1"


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


def check_files(revision, *paths):
    changed = git("diff", "--name-only", revision, "--", *paths)
    if changed:
        raise ValueError(f"Archive differs from {revision[:12]}: {changed.decode()}")


def check_studies():
    evidence = json.loads(published(BOUNDARY, "boundary/voc/evidence.json"))
    freeze = evidence["freeze"]
    collection = evidence["collection"]
    git("merge-base", "--is-ancestor", freeze, collection)
    git("merge-base", "--is-ancestor", collection, BOUNDARY)
    git("merge-base", "--is-ancestor", BOUNDARY, "HEAD")
    check_files(freeze, "results/boundary/inputs.json", "results/boundary/sample.csv")
    check_files(collection, "BOUNDARY_PROTOCOL.md", "tools/boundary_transfer.py")
    check_files(BOUNDARY, "results/boundary")
    for path, key in (
        ("results/boundary/inputs.json", "inputs.json"),
        ("tools/boundary_transfer.py", "tools/boundary_transfer.py"),
    ):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != evidence[key]:
            raise ValueError(f"Collection input changed: {path}")
    print("boundary", freeze[:12], "->", collection[:12], "->", BOUNDARY[:12])

    upgrade = "d8c753ab38c41f79440d903121bf070b01770c2d"
    candidates = "894c779c1e211b07bc1d1b18e8dea76bd5f12404"
    git("merge-base", "--is-ancestor", upgrade, candidates)
    git("merge-base", "--is-ancestor", candidates, ATTRIBUTION)
    git("merge-base", "--is-ancestor", ATTRIBUTION, "HEAD")
    check_files(upgrade, "UPGRADE_PROTOCOL.md")
    check_files(
        candidates,
        "CANDIDATE_PROTOCOL.md",
        "tools/candidate_probe.py",
        "tools/candidate_capture.py",
        "results/candidates/sample.csv",
    )
    check_files(
        ATTRIBUTION, "results/upgrade", "results/candidates", "results/attribution"
    )
    print("retention", upgrade[:12], "->", candidates[:12], "->", ATTRIBUTION[:12])


if __name__ == "__main__":
    check_studies()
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
