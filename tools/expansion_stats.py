"""Image-paired inference on sealed per-GT forecasts and four independent matches."""

from itertools import product

import numpy as np

from expansion import CELLS, predict
from paired import require

DRAWS = 10000
SEED = 20261229
PATTERNS = tuple("".join(bits) for bits in product("01", repeat=3))


def counts(cells, forecasts, key):
    require(predict(cells) == forecasts, "forecast drift")
    labeled = forecasts[key]
    row = dict(images=1, N=len(labeled), TP=0, FP=0, FN=0, TN=0)
    row.update({"pattern_" + s: 0 for s in PATTERNS})
    old = {c: cells[c]["old"][key]["hits"] for c in CELLS}
    person = {c: cells[c]["new"][key]["hits"] for c in CELLS}
    for g, pred in labeled.items():
        actual = old["11"][g] < 0
        if pred:
            outcome = "TP" if actual else "FP"
        else:
            outcome = "FN" if actual else "TN"
        row[outcome] += 1
        bits = "".join(str(int(old[c][g] < 0)) for c in CELLS[1:])
        row["pattern_" + bits] += 1
    row["discordant_images"] = int(row["FN"] + row["FP"] > 0)
    row["predicted_images"] = int(row["TP"] + row["FP"] > 0)
    row["actual_images"] = int(row["TP"] + row["FN"] > 0)
    row["reference_images"] = int(bool(labeled))
    row["old_gt"] = len(old["00"])
    row["person_gt"] = len(person["01"])
    for c in CELLS:
        for group, hits, baseline in (("old", old, "00"), ("new", person, "01")):
            require(hits[c].keys() == hits[baseline].keys(), "GT universe")
            prefix = group + "_" + c + "_"
            row[prefix + "fp"] = cells[c][group][key]["fp"]
            row[prefix + "tp"] = sum(v >= 0 for v in hits[c].values())
            if group == "new" and c != "11":
                continue
            pairs = [(v, hits[c][g]) for g, v in hits[baseline].items()]
            row[prefix + "loss"] = sum(a >= 0 > b for a, b in pairs)
            row[prefix + "gain"] = sum(b >= 0 > a for a, b in pairs)
            row[prefix + "switch"] = sum(a >= 0 and b >= 0 and a != b for a, b in pairs)
    require(
        row["old_01_loss"] == row["TP"] + row["FP"]
        and row["old_11_loss"] == row["TP"] + row["FN"],
        "confusion",
    )
    return row


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def metrics(sums):
    n, images = sums["N"], sums["images"]
    tp, fp, fn, tn = [sums[k] for k in ("TP", "FP", "FN", "TN")]
    rates = dict(
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        false_positive_rate=ratio(fp, fp + tn),
        false_negative_rate=ratio(fn, tp + fn),
        disagreement=ratio(fp + fn, n),
        fp_share=ratio(fp, n),
        fn_share=ratio(fn, n),
        predicted=tp + fp,
        actual=tp + fn,
        net_count=fn - fp,
        disagreement_count=fp + fn,
        improvement_over_predict_none=ratio(tp - fp, n),
    )
    for c in CELLS:
        rates["L" + c] = ratio(sums["old_" + c + "_loss"], n)
        rates["old_fp_per_image_" + c] = ratio(sums["old_" + c + "_fp"], images)
        rates["old_tp_net_loss_" + c] = (
            sums["old_" + c + "_loss"] - sums["old_" + c + "_gain"]
        )
    # Subtract integer numerators before testing for a zero contrast.
    alone = sums["old_10_loss"] - sums["old_00_loss"]
    rates["fusion_C1"] = ratio(fn - fp, n)
    rates["fusion_C0"] = ratio(alone, n)
    rates["interaction"] = ratio(fn - fp - alone, n)
    rates["delta_person_tp"] = sums["new_11_tp"] - sums["new_01_tp"]
    rates["delta_person_fp"] = sums["new_11_fp"] - sums["new_01_fp"]
    for c in ("01", "11"):
        hit, false = sums["new_" + c + "_tp"], sums["new_" + c + "_fp"]
        rates["person_recall_" + c] = ratio(hit, sums["person_gt"])
        rates["person_precision_" + c] = ratio(hit, hit + false)
        rates["person_fp_per_image_" + c] = ratio(false, images)
        rates["total_fp_per_image_" + c] = ratio(
            false + sums["old_" + c + "_fp"], images
        )
        rates["extra_fp_per_image_vs_00_" + c] = ratio(
            false + sums["old_" + c + "_fp"] - sums["old_00_fp"], images
        )
    for name in (
        "person_recall",
        "person_precision",
        "person_fp_per_image",
        "old_fp_per_image",
        "total_fp_per_image",
    ):
        rates["delta_" + name] = rates[name + "_11"] - rates[name + "_01"]
    return {**sums, **rates}


def weights(n):
    rng = np.random.Generator(np.random.PCG64(SEED))
    picks = rng.integers(n, size=(DRAWS, n))
    return np.vstack((np.ones(n), [np.bincount(p, minlength=n) for p in picks]))


def interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if valid.size else (None, None)
    return dict(
        value=float(values[0]) if np.isfinite(values[0]) else None,
        low=lo,
        high=hi,
        valid=len(valid),
    )


def summarize(rows, draws):
    names = list(rows[0])
    totals = draws @ np.array([[r[k] for k in names] for r in rows], dtype=float)
    results = metrics(dict(zip(names, totals.T, strict=True)))
    return {k: interval(v) for k, v in results.items()}


def blocks(pairs, draws):
    predicted, actual = np.asarray(pairs).T
    correct = predicted == actual
    baseline = actual == 12
    result = dict(
        accuracy=draws @ correct / len(pairs), constant12=draws @ baseline / len(pairs)
    )
    result["improvement"] = result["accuracy"] - result["constant12"]
    classes = np.unique(actual)
    balanced = np.full(len(draws), np.nan)
    if len(classes) > 1:
        balanced = np.mean(
            [
                ratio(draws @ (correct & (actual == b)), draws @ (actual == b))
                for b in classes
            ],
            axis=0,
        )
    result["balanced"] = balanced
    return {k: interval(v) for k, v in result.items()}
