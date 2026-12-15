"""Recompute three course baselines and pair them with the saved 2 s predictions."""
import csv
import os
from pathlib import Path
from itertools import product

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from ssvep import baseline as b

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SSVEP_DATA_DIR", ROOT / "data")).expanduser().resolve()
OUT = ROOT / "runs" / "task2"
REFERENCE = ROOT / "results" / "task2"
MODEL = "CNN+GRU-ODE"
METHODS = [*b.SCORERS, MODEL]
KEYS = list(product(range(1, 36), (5, 6), range(1, 41)))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        result = list(csv.DictReader(f))
    if [tuple(int(r[c]) for c in ("subject", "block", "target")) for r in result] != KEYS:
        raise ValueError(f"Missing or misordered trial keys in {path}")
    return result


def write(name, header, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    saved = read(ROOT / "results/task3_formal/2s_seed42/predictions.csv")
    trials = []
    for (s, block, target), row in zip(KEYS, saved):
        if (block, target) == (5, 1):
            b.load(DATA, s)
            print(f"S{s}/35", flush=True)
        x = b.get_trial(target, block)
        predicted = [b.predict(x, m)[0] for m in b.SCORERS]
        trials.append([s, block, target, *predicted, int(row["prediction"])])
    OUT.mkdir(parents=True, exist_ok=True)
    write("comparison_trials.csv", ["subject", "block", "target", *METHODS], trials)
    a = np.array(trials)
    summary = []
    for subject in range(36):
        group = a[a[:, 0] == subject] if subject else a
        for i, method in enumerate(METHODS):
            cm = np.zeros((40, 40), int)
            np.add.at(cm, (group[:, 2]-1, group[:, 3+i]-1), 1)
            p = cm.trace() / len(group)
            f1 = (2*cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
            itr = 0 if p <= .025 else 30*(np.log2(40) + p*np.log2(p) +
                ((1-p)*np.log2((1-p)/39) if p < 1 else 0))
            summary.append([f"S{subject}" if subject else "all", method, int(cm.trace()),
                            len(group), float(p), float(f1), float(itr)])
            if not subject:
                print(f"{method}: {cm.trace()}/{len(group)} ({p:.2%})")
    write("comparison.csv", ["scope", "method", "correct", "n", "accuracy", "macro_f1", "itr_bits_min"], summary)
    archive = read(REFERENCE / "comparison_trials.csv")
    np.testing.assert_array_equal(a[:, 3:], [[int(r[m]) for m in METHODS] for r in archive])
    print("All three baseline predictions and the archived model column match for 2,800 trials.")


if __name__ == "__main__":
    main()
