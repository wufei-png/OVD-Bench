"""Post hoc contrasts on the two completed studies' public ledgers."""

from collections import Counter, defaultdict
from statistics import median

from retention import rows


def boundary():
    folds = {row["image"]: i % 5 for i, row in enumerate(rows("boundary/sample.csv"))}
    training = defaultdict(list)
    for row in rows("boundary/voc/brackets.csv"):
        midpoint = (float(row["low"]) + float(row["high"])) / 2
        for fold in range(5):
            if folds[row["image"]] != fold:
                training[row["model"], row["direction"], fold].append(midpoint)
    thresholds = {key: median(values) for key, values in training.items()}

    cells = defaultdict(Counter)
    confusion = defaultdict(Counter)
    losses = []
    swaps = Counter()
    for row in rows("boundary/voc/decisions.csv"):
        if row["kind"] != "fixed":
            continue
        model, direction, image = row["model"], row["direction"], row["image"]
        point = float(row["t"])
        changed = int(row["block"]) != 0
        threshold = thresholds[model, direction, folds[image]]
        confusion[model][changed, point > threshold] += 1
        cells[model, direction, point][changed, point > float(row["estimate"])] += 1
        for event in row["events50"].split("|"):
            if event.endswith(">-1"):
                losses.append((image, event.split(":")[0]))
                score = event in row["score50"].split("|")
                box = event in row["box50"].split("|")
                swaps[score, box] += 1

    mixed = [c for c in cells.values() if len({actual for actual, _ in c}) == 2]
    correct = sum(c[True, True] + c[False, False] for c in mixed)
    print(
        "Mixed cells, all cells, correct, observations",
        len(mixed),
        len(cells),
        correct,
        sum(c.total() for c in mixed),
    )
    for model, counts in confusion.items():
        tp, fn = counts[True, True], counts[True, False]
        tn, fp = counts[False, False], counts[False, True]
        balanced = (tp / (tp + fn) + tn / (tn + fp)) / 2
        print(model, "median TP FN TN FP BA", tp, fn, tn, fp, balanced)
    print(
        "Losses, images, GT", len(losses), len({i for i, _ in losses}), len(set(losses))
    )
    print("Exact loss replay (score, box)", dict(swaps))


def retention():
    changes = Counter()
    for row in rows("attribution/old.csv"):
        if row["iou"] != "50":
            continue
        before = int(row["base_oof"]) >= 0
        after = int(row["delete_nms_oof"]) >= 0
        group = "person" if row["category"] == "1" else "other"
        if before != after:
            changes[group, "saved" if after else "lost"] += 1
    print("OOF old hits versus global", dict(changes))
    pairs = rows("attribution/paired.csv")
    for arm in ("base", "delete_nms"):
        person = sum(int(r[arm + "_person_fp"]) for r in pairs)
        total = sum(int(r[arm + "_fp50"]) for r in pairs)
        print(arm, "person and other FP", person, total - person)


if __name__ == "__main__":
    boundary()
    retention()
