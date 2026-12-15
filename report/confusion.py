"""Build the 2 s vector confusion matrix from the paper's test predictions.

Run python confusion.py. Optionally pass the project's 2s_seed42 directory
to verify the included data against predictions.csv and confusion.csv.
The generated CSV follows the original convention, without a header:
row i = true target i, column j = predicted target j, numbered from 1.
"""
from pathlib import Path
from itertools import product
import argparse
import csv

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
NAVY, TEAL, RUST, INK = "#204867", "#087A78", "#B74D1C", "#182F41"
CORRECT = [(60, 63, "#6FBEB4"), (64, 66, TEAL), (67, 69, NAVY)]
ERROR = [(1, 1, "#F2AE76"), (2, 2, RUST)]


def load_predictions(path):
    keyed = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            key = tuple(int(r[k]) for k in ("subject", "block", "target"))
            prediction = int(r["prediction"])
            if key in keyed or not 1 <= prediction <= 40:
                raise ValueError(f"Invalid or duplicate test trial {key}")
            keyed[key] = prediction
    if keyed.keys() != set(product(range(1, 36), (5, 6), range(1, 41))):
        raise ValueError("Expected exactly 35 subjects x 2 blocks x 40 targets.")
    return keyed


def make_figure(cm, path):
    names = {f.name for f in fm.fontManager.ttflist}
    cn = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                           "SimHei", "PingFang SC") if n in names), None)
    if not cn:
        raise SystemExit("Install a Chinese font, e.g. Noto Sans CJK SC.")
    mpl.rcParams.update({
        "font.family": ["DejaVu Sans", cn], "font.size": 7.3, "pdf.fonttype": 42,
        "axes.linewidth": .55, "axes.edgecolor": "#7B8D97", "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelpad": 2.7,
    })
    width, height = 3.49, 3.02
    fig = plt.figure(figsize=(width, height))
    side = 2.50
    ax = fig.add_axes([.36 / width, .375 / height, side / width, side / height])
    ax.set(xlim=(.5, 40.5), ylim=(40.5, .5),
           xlabel="预测目标编号", ylabel="真实目标编号")
    ticks = [1, *range(5, 41, 5)]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(length=2.2, width=.5, pad=2.1)
    for boundary in np.arange(5.5, 40.5, 5):
        ax.axvline(boundary, lw=.39, color="#DCE4E9", zorder=0)
        ax.axhline(boundary, lw=.39, color="#DCE4E9", zorder=0)
    for i, j in zip(*np.nonzero(cm)):
        bins = CORRECT if i == j else ERROR
        color = next((c for lo, hi, c in bins if lo <= cm[i, j] <= hi), None)
        if color is None:
            raise ValueError(f"Count {cm[i,j]} at ({i+1}, {j+1}) outside the paper's legend.")
        ax.add_patch(Rectangle((j+.52, i+.52), .96, .96, facecolor=color,
                               edgecolor="none", zorder=1))

    def legend_entry(y, label, color, outline="none"):
        fig.add_artist(Rectangle((2.936 / width, (y-.052) / height),
                                 .104 / width, .104 / height, transform=fig.transFigure,
                                 facecolor=color, edgecolor=outline, linewidth=.5))
        fig.text(3.074 / width, y / height, label, va="center", fontsize=7.05)

    for y, name, bins in ((2.68, "判对（条）", CORRECT), (1.60, "误判（条）", ERROR)):
        fig.text(2.927 / width, y / height, name, va="center", fontsize=7.55)
        for n, (lo, hi, color) in enumerate(bins, start=1):
            legend_entry(y-.214*n, str(lo) if lo == hi else f"{lo}–{hi}", color)
    legend_entry(.68, "0 条", "white", "#9BACB4")
    fig.savefig(path, metadata={"Creator": "SSVEP report", "CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", help="Original 2s_seed42 directory")
    args = parser.parse_args()
    test = load_predictions(ROOT / "data" / "predictions_2s.csv")
    cm = np.zeros((40, 40), dtype=int)
    for (_, _, t), p in test.items():
        cm[t-1, p-1] += 1
    if args.run_dir:
        if test != load_predictions(args.run_dir / "predictions.csv"):
            raise ValueError("Predictions do not match the supplied run.")
        np.testing.assert_array_equal(cm, np.loadtxt(args.run_dir / "confusion.csv",
                                                     delimiter=",", dtype=int))
        print("All 2,800 predictions and 1,600 matrix cells match the project.")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    print(f"Correct: {cm.trace()}/{cm.sum()} ({cm.trace()/cm.sum():.2%})")
    print(f"Errors: {off.sum()} across {np.count_nonzero(off)} directed target pairs")
    print(f"1 per pair: {(off==1).sum()}, 2 per pair: {(off==2).sum()}")
    (ROOT / "fig").mkdir(exist_ok=True)
    (ROOT / "analysis").mkdir(exist_ok=True)
    make_figure(cm, ROOT / "fig" / "confusion.pdf")
    with (ROOT / "analysis" / "confusion_2s.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(cm.tolist())


if __name__ == "__main__":
    main()
