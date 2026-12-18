"""Verify 35-subject reruns against saved trial labels. Run from the repository root."""
import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from experiments import make, predict, COUNTS
from ssvep import data
from ssvep.plots import write
from ssvep.training import metrics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "rerun"
BASE = ROOT / "results/task3_formal/2s_seed42"
KEYS = list(itertools.product(range(1, 36), (5, 6), range(1, 41)))
Y = np.array([t-1 for _, _, t in KEYS])


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(raw, dest):
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if raw:
        sets, stats = data.split(2, "cpu", list(range(1, 36)), True)
        test, labels = sets[2]
        np.testing.assert_array_equal(labels.numpy(), Y)
    draws = np.random.default_rng(42).integers(35, size=(10000, 35))
    summary, subjects, timing = [], [], []
    for name in COUNTS:
        folder = BASE if name == 'full' else RESULTS / name
        weight = 'GRUODE_2s.pth' if name == 'full' else f'rerun_{name}.pth'
        ck = torch.load(ROOT/'checkpoint'/weight, map_location='cpu', weights_only=True)
        if name != 'full':
            cfg = ck['config']
            require(cfg['variant'] == name and cfg['seed'] == 42 and
                    cfg['subjects'] == list(range(1, 36)), name + ' config')
        rows = read(folder/'predictions.csv')
        keys = [(int(r['subject']), int(r['block']), int(r['target'])) for r in rows]
        require(keys == KEYS, name + ' trial IDs')
        p = np.array([int(r['prediction'])-1 for r in rows])
        require(np.all((p >= 0) & (p < 40)), name + ' class range')
        hist = read(folder/'history.csv')
        best = max(hist, key=lambda h: (float(h['val_acc']), -float(h['val_loss'])))
        record = read(folder/'metrics.csv')[0]
        require(int(best['epoch']) == ck['epoch'] == int(record['epoch']), name + ' best epoch')
        model = make(name, np.zeros(40), np.zeros(40))
        model.load_state_dict(ck['weights'], strict=True)
        model.eval()
        if raw:
            torch.testing.assert_close(ck['stats'], stats, atol=1e-9, rtol=1e-9)
            np.testing.assert_array_equal(predict(model, test).argmax(1).numpy(), p)
            print(name, 'all 2800 predictions match')
            with torch.inference_mode():
                model(test[:1])[0].argmax().item()
                for i, sample in enumerate(test[::80], 1):
                    start = time.perf_counter()
                    model(sample[None])[0].argmax().item()
                    timing.append(dict(model=name, subject=i, ms=(time.perf_counter()-start)*1000))
        acc, f1, _ = metrics(Y, p, 2)
        np.testing.assert_allclose([acc, f1], [float(record['accuracy']), float(record['macro_f1'])])
        correct = (p == Y).reshape(35, 80)
        if name == 'full':
            base = correct
        diff = base.sum(1) - correct.sum(1)
        low, high = np.percentile(diff[draws].mean(1) * 100/80, [2.5, 97.5])
        summary.append(dict(model=name, epoch=ck['epoch'], epochs=len(hist), params=COUNTS[name],
                            correct=int(correct.sum()), n=len(p), accuracy=acc, macro_f1=f1,
                            gap_pp=diff.mean()*100/80, low_pp=low, high_pp=high,
                            full_wins=int((diff>0).sum()), ties=int((diff==0).sum()),
                            full_losses=int((diff<0).sum()), both_right=int((correct & base).sum()),
                            full_only=int((~correct & base).sum()), other_only=int((correct & ~base).sum()),
                            both_wrong=int((~correct & ~base).sum())))
        print(name, 'epoch', ck['epoch'], 'accuracy', f'{acc:.4%}', 'macro F1', f'{f1:.4%}')
        for i, count in enumerate(correct.sum(1)):
            subjects.append(dict(model=name, subject=i+1, correct=count, accuracy=count/80,
                                 gap_pp=diff[i]*100/80))
        cm = np.zeros((40, 40), int)
        np.add.at(cm, (Y, p), 1)
        np.savetxt(dest/f'{name}_confusion.csv', cm, delimiter=',', fmt='%d')
    write(dest/'comparison.csv', summary)
    write(dest/'subjects.csv', subjects)
    if raw:
        write(dest/'cpu_latency.csv', timing)
    return summary, subjects


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='store_true', help='Also recompute predictions and CPU timing from EEG')
    parser.add_argument('--out', type=Path, default=ROOT/'runs/rerun_check')
    args = parser.parse_args()
    verify(args.raw, args.out)

