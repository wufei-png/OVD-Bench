"""Recompute descriptive prefix and intervention counts from the public tables."""

import csv
from collections import Counter
from pathlib import Path

from paired import require


def summarize(folder):
    with (folder / "natural.csv").open() as stream:
        natural = list(csv.DictReader(stream))
    with (folder / "deletions.csv").open() as stream:
        deletions = list(csv.DictReader(stream))
    for fusion in ("0", "1"):
        rows = [r for r in natural if r["fusion"] == fusion]
        require(len(rows) == 512 * 6, "natural scope")
        print(
            fusion,
            [
                sum(int(r["hits_50"]) for r in rows if not key or int(r[key]))
                for key in ("", "any_image", "removed", "removed_kept")
            ],
        )
    changed = [r for r in natural if r["old_sequence"] != r["new_sequence"]]
    print(
        "changed",
        len(changed),
        len({r["image"] for r in changed}),
        Counter((r["category"], r["kept"], r["removed_kept"]) for r in changed),
    )
    require(
        len(deletions) == sum(int(r["candidates"]) for r in natural), "deletion scope"
    )
    metrics = (
        "released",
        "blocked",
        "lost_50",
        "gained_50",
        "switched_50",
        "lost_75",
        "gained_75",
        "switched_75",
    )
    for name, rows in (
        ("suppressed", [r for r in deletions if r["removed_kept"] == "0"]),
        ("kept", [r for r in deletions if r["removed_kept"] == "1"]),
        (
            "multiple kept",
            [r for r in deletions if r["removed_kept"] == "1" and int(r["kept"]) > 1],
        ),
        (
            "nonempty prefix",
            [r for r in deletions if r["removed_kept"] == "1" and int(r["prefix"]) > 0],
        ),
    ):
        print(
            name,
            len(rows),
            {
                k: (sum(int(r[k]) > 0 for r in rows), sum(int(r[k]) for r in rows))
                for k in metrics
            },
        )
        if name == "suppressed":
            require(
                all(
                    r["old_sequence"] == r["new_sequence"]
                    and all(int(r[k]) == 0 for k in metrics)
                    for r in rows
                ),
                "suppressed deletion",
            )


if __name__ == "__main__":
    summarize(Path("results/expansion/prefix"))
