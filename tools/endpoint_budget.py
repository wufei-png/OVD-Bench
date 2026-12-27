"""Post hoc .50 IoU operating points; only NumPy and public ledgers required."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "endpoints"
BUDGET = ROOT / "budget"
MODES = ("fixed15", "fixed25", "fit_fp", "fit_tp", "oof_fp", "oof_tp")
FIELDS = (
    "gt",
    "v8_tp",
    "v8_fp",
    "tp",
    "fp",
    "common",
    "lost",
    "gained",
    "missed",
    "delta_tp",
    "delta_fp",
)


def save(name, rows):
    with (BUDGET / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def thresholds(scores, gt, weights, fp_limit, tp_target):
    """Descending scores, zero multiplicity means unavailable for calibration."""
    active = np.flatnonzero(weights)
    score = scores[active]
    labels = gt[active]
    mass = weights[active]
    false = np.cumsum(mass * (labels == 0))
    hits = np.cumsum(mass * (labels > 0))
    over = np.searchsorted(false, fp_limit, side="right")
    if over < len(score):
        over = np.searchsorted(-score, -score[over])
    enough = np.searchsorted(hits, tp_target)
    if not over or enough == len(score) or not tp_target:
        raise ValueError("No feasible observed threshold")
    return score[over - 1], score[enough]


class Study:
    def __init__(self):
        with (ROOT / "geometry-0.15.csv").open() as stream:
            images = {
                int(row["image"]): pos for pos, row in enumerate(csv.DictReader(stream))
            }
        if len(images) != 5000:
            raise ValueError("Image coverage")
        self.folds = np.arange(len(images)) % 5
        image, category, annotation, location = np.loadtxt(
            ROOT / "gt-0.15.csv",
            delimiter=",",
            skiprows=1,
            dtype=int,
            usecols=(0, 1, 2, 3),
            unpack=True,
        )
        position = np.array([images[number] for number in image])
        self.categories = np.unique(category)
        hit = location >= 0
        self.truth = position, category, hit
        self.false = np.loadtxt(
            BUDGET / "v8_fp.csv", delimiter=",", skiprows=1, dtype=int, unpack=True
        )
        data = np.loadtxt(BUDGET / "ranked.csv", delimiter=",", skiprows=1)
        order = np.argsort(-data[:, 3], kind="stable")
        self.score = data[order, 3]
        self.pos, self.cat, self.gt = data[order][:, [0, 1, 4]].astype(int).T
        self.common = np.isin(self.gt, annotation[hit])
        self.fold = self.folds[self.pos]
        self.size = int(max(self.categories)) + 1

    def fit(self, weights, fold):
        position, _, hit = self.truth
        false_pos, _, count = self.false
        train = weights * (self.folds != fold)
        target = train[position] @ hit
        limit = train[false_pos] @ count
        return thresholds(self.score, self.gt, train[self.pos], limit, target)

    def cuts(self, weights):
        fixed = np.array([[0.15] * 5, [0.25] * 5])
        full = np.repeat(np.array(self.fit(weights, -1))[:, None], 5, axis=1)
        cross = np.array([self.fit(weights, fold) for fold in range(5)]).T
        return np.vstack((fixed, full, cross))

    def measure(self, weights, cuts):
        position, category, hit = self.truth
        false_pos, false_cat, count = self.false

        def grouped(classes, mass):
            return np.bincount(classes, weights=mass, minlength=self.size).astype(int)

        eligible = grouped(category, weights[position])
        reference = grouped(category, weights[position] * hit)
        before = grouped(false_cat, weights[false_pos] * count)
        values = []
        for cut in cuts:
            mass = weights[self.pos] * (self.score >= cut[self.fold])
            tp = grouped(self.cat, mass * (self.gt > 0))
            fp = grouped(self.cat, mass * (self.gt == 0))
            common = grouped(self.cat, mass * self.common)
            lost = reference - common
            gained = tp - common
            values.append(
                np.stack(
                    (
                        eligible,
                        reference,
                        before,
                        tp,
                        fp,
                        common,
                        lost,
                        gained,
                        eligible - reference - gained,
                        tp - reference,
                        fp - before,
                    ),
                    axis=1,
                )
            )
        result = np.stack(values)
        result[:, 0] = result.sum(axis=1)
        return result

    def fold_rows(self, cuts):
        rows = []
        for fold in range(5):
            test = (self.folds == fold).astype(int)
            local = cuts[4:, fold : fold + 1].repeat(5, axis=1)
            train_values = self.measure(1 - test, local)[:, 0]
            test_values = self.measure(test, local)[:, 0]
            for name, cut, train, held in zip(
                MODES[4:], local, train_values, test_values, strict=True
            ):
                rows.append(
                    dict(
                        mode=name,
                        fold=fold,
                        threshold=cut[0],
                        train_v8_tp=train[1],
                        train_v8_fp=train[2],
                        train_tp=train[3],
                        train_fp=train[4],
                        **dict(zip(FIELDS, held, strict=True)),
                    )
                )
        return rows


def bootstrap(study, draws):
    rng = np.random.Generator(np.random.PCG64(11703))
    for _ in range(draws):
        weights = np.zeros(len(study.folds), int)
        for fold in range(5):
            sample = weights[fold::5]
            sample[:] = np.bincount(
                rng.integers(len(sample), size=len(sample)), minlength=len(sample)
            )
        yield study.measure(weights, study.cuts(weights))


def run():
    study = Study()
    weights = np.ones(len(study.folds), int)
    cuts = study.cuts(weights)
    point = study.measure(weights, cuts)
    save("folds.csv", study.fold_rows(cuts))
    draws = np.stack(list(bootstrap(study, 2000)))
    rows = []
    for index, name in enumerate(MODES):
        for category in [0, *study.categories]:
            observed = point[index, category]
            row = dict(
                mode=name,
                category=category,
                threshold=cuts[index, 0] if index < 4 else None,
                **dict(zip(FIELDS, observed, strict=True)),
            )
            for field in ("lost", "gained", "delta_tp", "delta_fp"):
                column = FIELDS.index(field)
                low, high = np.percentile(
                    draws[:, index, category, column], [2.5, 97.5]
                )
                row[field + "_low"], row[field + "_high"] = low, high
            rows.append(row)
    save("summary.csv", rows)


if __name__ == "__main__":
    run()
