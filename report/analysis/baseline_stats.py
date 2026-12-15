"""Recompute the paired 2 s comparison from saved per-trial predictions.

Usage: python analysis/baseline_stats.py [directory_with_comparison_csvs]

Outputs are written next to this script. The aggregate macro F1 uses a
pooled confusion matrix. Accuracy and F1 are fractions. All differences
and their confidence bounds are in percentage points (CNN minus baseline).
Bootstrap resampling preserves both blocks and all methods for each person.
"""
import argparse
import csv
import math
from itertools import product
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
BASELINES = ("spectrum", "cca", "fbcca")
MODEL = "CNN+GRU-ODE"
METHODS = (*BASELINES, MODEL)
SUBJECTS = range(1, 36)
KEYS = list(product(SUBJECTS, (5, 6), range(1, 41)))
SCOPES = ("all", *(f"S{s}" for s in SUBJECTS))


def index_csv(path, key, expected):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            k = key(row)
            if k in records:
                raise ValueError(f"{path}:{line} duplicate key {k}")
            records[k] = row
    if records.keys() != set(expected):
        raise ValueError(f"{path} has missing or unexpected keys")
    return records


def trial_key(row):
    return tuple(int(row[k]) for k in ("subject", "block", "target"))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(y, p):
    counts = np.bincount((y - 1) * 40 + p - 1, minlength=1600).reshape(40, 40)
    acc = float((p == y).mean())
    f1 = float(np.mean(2 * np.diag(counts) / (counts.sum(0) + counts.sum(1))))
    bits = 0.0 if acc <= 1 / 40 else math.log2(40) + acc * math.log2(acc)
    if 1 / 40 < acc < 1:
        bits += (1 - acc) * math.log2((1 - acc) / 39)
    return dict(correct=int((p == y).sum()), n=len(y), accuracy=acc,
                macro_f1=f1, itr_bits_min=30 * bits)


def main(folder):
    trials = index_csv(folder / "comparison_trials.csv", trial_key, KEYS)
    reference = index_csv(folder / "comparison.csv", lambda r: (r["scope"], r["method"]),
                          product(SCOPES, METHODS))
    y = np.array([k[2] for k in KEYS])
    pred = np.array([[int(trials[k][m]) for m in METHODS] for k in KEYS])
    if (pred < 1).any() or (pred > 40).any():
        raise ValueError("Target predictions must be in 1..40")
    model_file = folder / "predictions_2s.csv"
    if not model_file.is_file():
        model_file = folder / "2s_seed42" / "predictions.csv"
    if model_file.is_file():
        model_rows = index_csv(model_file, trial_key, KEYS)
        np.testing.assert_array_equal(pred[:, -1], [int(model_rows[k]["prediction"]) for k in KEYS])
        print("Matched all 2,800 CNN predictions with", model_file.name)

    scores = []
    for i, scope in enumerate(SCOPES):
        subset = slice(None) if i == 0 else slice(80 * (i - 1), 80 * i)
        for j, method in enumerate(METHODS):
            measured = metrics(y[subset], pred[subset, j])
            ref = reference[scope, method]
            for field, value in measured.items():
                if not math.isclose(value, float(ref[field]), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"{scope} / {method} / {field} disagrees with comparison.csv")
            scores.append(dict(scope=scope, method=method, **measured))

    ok = pred == y[:, None]
    by_subject = ok.reshape(35, 80, 4).mean(axis=1)
    draws = np.random.default_rng(42).integers(35, size=(10_000, 35))
    boot_accuracy = by_subject[draws].mean(axis=1)
    for j, record in enumerate(scores[:4]):
        low, high = np.percentile(boot_accuracy[:, j], [2.5, 97.5])
        record.update(accuracy_low=low, accuracy_high=high)
    paired = []
    for j, name in enumerate(BASELINES):
        delta = 100 * (by_subject[:, -1] - by_subject[:, j])
        low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
        b, m = ok[:, j], ok[:, -1]
        paired.append(dict(
            baseline=name, model=MODEL, delta_pp=delta.mean(), low_pp=low, high_pp=high,
            improved=int((delta > 0).sum()), tied=int((delta == 0).sum()),
            decreased=int((delta < 0).sum()), wrong_to_correct=int((~b & m).sum()),
            correct_to_wrong=int((b & ~m).sum()), both_correct=int((b & m).sum()),
            both_wrong=int((~b & ~m).sum()), net_correct=int(m.sum() - b.sum())))
    save("baseline_overview.csv", scores[:4])
    save("baseline_subjects.csv", scores[4:])
    save("baseline_paired.csv", paired)
    print("Verified 2,800 keys and 144 aggregate or subject-level records.")
    for item in paired:
        print("{baseline}: {delta_pp:.2f} pp [{low_pp:.2f}, {high_pp:.2f}], "
              "W/T/L={improved}/{tied}/{decreased}, "
              "corrected={wrong_to_correct}, introduced={correct_to_wrong}".format(**item))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, nargs="?", default=OUT.parent / "data")
    main(parser.parse_args().data_dir)
