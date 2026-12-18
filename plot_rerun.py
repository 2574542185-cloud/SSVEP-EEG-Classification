"""Regenerate plots for the new CPU runs. Never overwrite original report figures."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from verify_rerun import RESULTS, BASE, read, COUNTS

COLORS = ['#183954', '#b34e22', '#8a6512', '#007977']
LABELS = ['Full GRU-ODE', 'Without projection', 'Linear encoder', 'Dual-MH-FreqSSM']
plt.rcParams.update({'font.size': 9, 'axes.spines.top':False, 'axes.spines.right':False,
                     'pdf.fonttype':42, 'axes.titleweight':'bold', 'axes.titlelocation':'left'})


def render(tables, dest):
    dest.mkdir(exist_ok=True, parents=True)
    summary = read(tables/'comparison.csv')
    subjects = read(tables/'subjects.csv')
    timing = read(tables/'cpu_latency.csv')
    def export(fig, name):
        fig.tight_layout(pad=1.3)
        fig.savefig(dest/(name+'.pdf'), bbox_inches='tight')
        plt.close(fig)

    def paired(indices, name):
        fig, axes = plt.subplots(len(indices), 1, figsize=(8, 2.45*len(indices)), squeeze=False)
        for i, ax in zip(indices, axes.flat):
            key = list(COUNTS)[i]
            gaps = [float(s['gap_pp']) for s in subjects if s['model']==key]
            ax.bar(range(1,36), gaps, color=['#007977' if g>=0 else '#bd511c' for g in gaps])
            ax.axhline(0, color='#183954', lw=.7)
            ax.axhline(np.mean(gaps), color='#183954', ls='--', lw=1)
            ax.set_title(f'Full GRU-ODE minus {LABELS[i]}    |    mean {np.mean(gaps):+.2f} pp')
            ax.set(ylabel='Accuracy gap (pp)', xticks=range(1,36), xlim=(.25,35.75))
            ax.tick_params(axis='x', labelsize=7)
        axes[-1,0].set_xlabel('Subject')
        export(fig, name)
    paired([1,2], '08_ablation_by_subject')
    paired([3], '10_dual_by_subject')

    fig, ax = plt.subplots(figsize=(6,2.3))
    vals = [float(row['accuracy'])*100 for row in summary[:3]]
    ax.barh(LABELS[:3], vals, color=COLORS[:3], height=.6)
    ax.invert_yaxis()
    ax.set(xlabel='Test accuracy (%)', xlim=(0,100))
    ax.set_title('Ablation study   /   2,800 trials')
    for i,v in enumerate(vals):
        ax.text(v-1.3,i,f'{v:.2f}%',ha='right',va='center',color='white',weight='bold')
    export(fig,'09_ablation_accuracy')

    fig, axes = plt.subplots(2,1,figsize=(6.4,4.5),sharex=True,sharey=True)
    for i, ax in zip([0,3], axes):
        hist = read((BASE if i==0 else RESULTS/'dual')/'history.csv')
        epochs = [int(r['epoch']) for r in hist]
        for k,c in [('acc',COLORS[0]),('val_acc',COLORS[3])]:
            ax.plot(epochs, [100*float(r[k]) for r in hist],color=c,label='Train' if k=='acc' else 'Validation')
        epoch=int(summary[i]['epoch'])
        ax.scatter(epoch,100*float(hist[epoch-1]['val_acc']),c=COLORS[1],zorder=4)
        ax.set(ylabel='Accuracy (%)', ylim=(0,104))
        ax.set_title(f'{LABELS[i]}   /   selected epoch {epoch}')
        ax.legend(loc='lower right',ncol=2,frameon=False)
    axes[1].set_xlabel('Epoch')
    export(fig,'11_learning')

    fig, ax = plt.subplots(figsize=(6.3,2.3))
    ms = [np.mean([float(r['ms']) for r in timing if r['model']==n]) for n in ('full','dual')]
    ratio=[100*float(summary[-1]['params'])/float(summary[0]['params']),100*ms[1]/ms[0]]
    ax.barh(['Parameters','CPU latency'],ratio,height=.52,color=COLORS[3])
    for i,v in enumerate(ratio):
        ax.text(v+1,i,f'{v:.1f}%',va='center')
    ax.set(xlabel='Relative to full GRU-ODE (%)', xlim=(0,max(105,max(ratio)+15)))
    ax.set_title('Dual-MH-FreqSSM   /   single-trial CPU comparison')
    export(fig,'12_efficiency')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=RESULTS)
    parser.add_argument('--out',type=Path,default=Path('runs/rerun_figures'))
    args=parser.parse_args()
    render(args.tables,args.out)
