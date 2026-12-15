"""Summarize the three saved test prediction tables, using Python 3.10+.

Run: python summarize.py [path/to/eeg_fenlei]
Outputs are written beside this script. All accuracy/recall values are
fractions. Subject quartiles use linear interpolation at rank (n - 1) * p.
"""
import argparse
import csv
import statistics
from collections import Counter
from itertools import pairwise, product
from pathlib import Path


OUT = Path(__file__).resolve().parent
SUBJECTS = range(1, 36)
BLOCKS = (5, 6)
TARGETS = range(1, 41)
WINDOWS = (0.5, 1, 2)
KEYS = set(product(SUBJECTS, BLOCKS, TARGETS))


def read_correctness(source):
    results = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            key = tuple(int(row[k]) for k in ("subject", "block", "target"))
            predicted = int(row["prediction"])
            if key not in KEYS or key in results or predicted not in TARGETS:
                raise ValueError(f"{source}:{line}: invalid or duplicate trial {row}")
            results[key] = predicted == key[2]
    if results.keys() != KEYS:
        raise ValueError(f"{source}: missing {len(KEYS - results.keys())} trials")
    return results


def save(filename, records):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(root):
    def source(t):
        if root is None:
            return OUT.parent / "data" / f"predictions_{t:g}s.csv"
        return root / "results" / "task3_formal" / f"{t:g}s_seed42" / "predictions.csv"
    correct = {t: read_correctness(source(t)) for t in WINDOWS}
    overview, recalls, changes = [], [], []
    per_subject = len(BLOCKS) * len(TARGETS)
    per_block = len(SUBJECTS) * len(TARGETS)
    per_target = len(BLOCKS) * len(SUBJECTS)
    for t, flags in correct.items():
        individual = {s: sum(flags[s, b, k] for b, k in product(BLOCKS, TARGETS)) / per_subject
                      for s in SUBJECTS}
        q1, q2, q3 = statistics.quantiles(individual.values(), n=4, method="inclusive")
        row = dict(seconds=t, trials=len(flags), correct=sum(flags.values()),
                   subjects=len(SUBJECTS), trials_per_subject=per_subject,
                   subject_min=min(individual.values()), subject_q1=q1,
                   subject_median=q2, subject_q3=q3, subject_max=max(individual.values()),
                   subjects_perfect=sum(a == 1 for a in individual.values()),
                   trials_per_block=per_block)
        for b in BLOCKS:
            n = sum(flags[s, b, k] for s, k in product(SUBJECTS, TARGETS))
            row[f"block{b}_correct"] = n
            row[f"block{b}_accuracy"] = n / per_block
        overview.append(row)
        for k in TARGETS:
            n = sum(flags[s, b, k] for s, b in product(SUBJECTS, BLOCKS))
            recalls.append(dict(seconds=t, target=k, correct=n, trials=per_target,
                                recall=n / per_target))
    for t1, t2 in pairwise(WINDOWS):
        counts = Counter((correct[t1][k], correct[t2][k]) for k in KEYS)
        changes.append(dict(from_seconds=t1, to_seconds=t2, paired_trials=len(KEYS),
                            wrong_to_correct=counts[False, True],
                            correct_to_wrong=counts[True, False],
                            both_correct=counts[True, True], both_wrong=counts[False, False],
                            net_correct=counts[False, True] - counts[True, False]))
    save("overview.csv", overview)
    save("recall_by_target.csv", recalls)
    save("transitions.csv", changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", type=Path, help="Path to the eeg_fenlei project")
    summarize(parser.parse_args().project)
