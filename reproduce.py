"""Rebuild the published statistics and plots in runs/report from committed files."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
OUT = ROOT / "runs" / "report"
FORMAL = ROOT / "results/task3_formal"
DATA = OUT / "data"
SCRIPTS = ("analysis/summarize.py", "analysis/baseline_stats.py", "figures.py",
           "montage.py", "paired_plot.py", "confusion.py")


def stage():
    # Keep all generated files out of the versioned sources and results.
    for subdir in ("data", "analysis", "fig"):
        (OUT / subdir).mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        shutil.copyfile(REPORT / name, OUT / name)
    for name in ("targets.csv", "64-channels.loc"):
        shutil.copyfile(REPORT / "metadata" / name, DATA / name)
    for name in ("waveforms.csv", "spectra.csv", "summary.csv"):
        shutil.copyfile(ROOT / "results/task1" / name, DATA / name)
    for name in ("comparison_trials.csv", "comparison.csv"):
        shutil.copyfile(ROOT / "results/task2" / name, DATA / name)
    for name in ("duration_metrics.csv", "paired.csv", "subject_accuracy.csv"):
        shutil.copyfile(FORMAL / name, DATA / name)
    for t in ("0.5", "1", "2"):
        for name in ("history", "predictions"):
            shutil.copyfile(FORMAL / f"{t}s_seed42/{name}.csv", DATA / f"{name}_{t}s.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagram", action="store_true", help="Also rebuild Fig. 3 using XeLaTeX")
    args = parser.parse_args()
    stage()
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs/.mpl"))
    for name in SCRIPTS:
        cmd = [sys.executable, str(OUT / name)]
        if name == "confusion.py":
            cmd.append(str(FORMAL / "2s_seed42"))
        subprocess.run(cmd, cwd=OUT, check=True)
    if args.diagram:
        subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                        f"-output-directory={OUT / 'fig'}", "diagram.tex"], cwd=REPORT, check=True)
    else:
        shutil.copyfile(REPORT / "fig/diagram.pdf", OUT / "fig/diagram.pdf")
    for source in (REPORT / "fig").glob("*.pdf"):
        if not (OUT / "fig" / source.name).is_file():
            raise RuntimeError("Missing figure " + source.name)
    print("Output:", OUT)


if __name__ == "__main__":
    main()
