"""Run the controlled duration study from the project root with python -m ssvep.task3."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results' / 'task3_formal'
OUT = ROOT / 'runs' / 'task3'
WINDOWS = (0.5, 1, 2)


def checkpoint(sec):
    return ROOT / 'checkpoint' / f'GRUODE_{sec:g}s.pth'


def analyze():
    """Check all predictions against the paired design before reporting."""
    import numpy as np
    import torch
    from .plots import rows, write, plt, export
    from .training import metrics

    keys = [(s, b, k) for s in range(1, 36) for b in (5, 6) for k in range(1, 41)]
    y = np.array([k-1 for _, _, k in keys])
    # Sample people, keeping their two blocks and all three windows together.
    draws = np.random.default_rng(42).integers(35, size=(10000, 35))
    table, individuals, paired = [], [], []
    previous = settings = None
    for sec in WINDOWS:
        folder = SOURCE / f'{sec:g}s_seed42'
        ck = torch.load(checkpoint(sec),
                        map_location='cpu', weights_only=True)
        config = {k:v for k,v in ck.items() if k not in ('seconds', 'stats', 'weights', 'epoch')}
        if settings is None:
            settings = config
        assert config == settings and ck['seconds'] == sec
        hist = rows(folder/'history.csv')
        assert len(hist) == 50 or len(hist) == int(ck['epoch']) + 25 < 50
        from .training import learning_rate
        for i, record in enumerate(hist, 1):
            assert int(record['epoch']) == i
            assert np.isclose(float(record['lr']), learning_rate(SimpleNamespace(**config), i))
        best = max(hist, key=lambda r: (float(r['val_acc']), -float(r['val_loss'])))
        assert ck['epoch'] == int(best['epoch'])
        trials = rows(folder/'predictions.csv')
        assert [(int(r['subject']), int(r['block']), int(r['target'])) for r in trials] == keys
        pred = np.array([int(r['prediction'])-1 for r in trials])
        assert np.all((0 <= pred) & (pred < 40))
        acc, f1, itr = metrics(y, pred, sec)
        rec = rows(folder/'metrics.csv')[0]
        np.testing.assert_allclose([acc,f1,itr], [float(rec[k]) for k in ('accuracy','macro_f1','itr')])
        correct = (y == pred).reshape(35, 80)
        per = correct.mean(axis=1)
        low, high = np.percentile(per[draws].mean(1), [2.5, 97.5])
        table.append(dict(seconds=sec, samples=round(sec*250), completed_epochs=len(hist), epoch=ck['epoch'],
                          val_accuracy=best['val_acc'], correct=correct.sum(), total=len(y),
                          accuracy=acc, low=low, high=high, macro_f1=f1, itr=itr,
                          itr_plus_1s=itr*sec/(sec+1)))
        individuals.append(per)
        if previous is not None:
            delta = per - previous
            lower, upper = np.percentile(delta[draws].mean(1)*100, [2.5,97.5])
            paired.append(dict(start=table[-2]['seconds'], end=sec,
                               delta_pp=delta.mean()*100, low_pp=lower, high_pp=upper,
                               improved=(delta>0).sum(), tied=(delta==0).sum(),
                               decreased=(delta<0).sum()))
        previous = per
    write(OUT/'duration_metrics.csv', table)
    write(OUT/'paired.csv', paired)
    write(OUT/'subject_accuracy.csv', [dict(subject=i+1, **{
        f'{sec:g}s': a[i] for sec,a in zip(WINDOWS,individuals)}) for i in range(35)])

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for ax in axes:
        ax.set(xticks=WINDOWS, xlabel='EEG window (s)', xlim=(.3,5.25))
        ax.grid(axis='y', alpha=.2)
    ax = axes[0]
    acc = np.array([r['accuracy'] for r in table])*100
    ax.fill_between(WINDOWS, [r['low']*100 for r in table], [r['high']*100 for r in table],
                    color='#207b92', alpha=.16, label='95% subject bootstrap interval')
    ax.plot(WINDOWS, acc, 'o-', color='#125b78', lw=2)
    for sec, value in zip(WINDOWS,acc):
        ax.annotate(f'{value:.1f}', (sec,value), xytext=(0,8), textcoords='offset points', ha='center')
    ax.set(ylabel='Accuracy (%)', ylim=(max(0,acc.min()-14),106))
    for a in axes:
        a.set_xlim(min(WINDOWS)-.2, max(WINDOWS)+.2)
    ax.set_title('A   Test accuracy', loc='left', fontweight='bold')
    ax.legend(frameon=False, loc='lower right')
    ax = axes[1]
    ax.plot(WINDOWS, [r['itr'] for r in table], 'o-', color='#125b78', lw=2, label='EEG window only')
    ax.plot(WINDOWS, [r['itr_plus_1s'] for r in table], 's--', color='#ba542b',
            label='With 1 s overhead')
    ax.set(ylabel='ITR (bits/min)', ylim=(0,max(r['itr'] for r in table)*1.1))
    ax.set_title('B   Estimated information transfer rate', loc='left', fontweight='bold')
    ax.legend(frameon=False)
    export(fig, OUT/'window_effect')
    make_brief(table, paired)


def make_brief(table, paired):
    """One-page course handout. Keep the detailed measurements in the CSVs."""
    from .plots import plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    try:
        font_manager.findfont('Microsoft YaHei', fallback_to_default=False)
    except ValueError:
        print('Install Microsoft YaHei to reproduce the Chinese PDF.')
        return
    fig = plt.figure(figsize=(8.27, 11.69))
    navy, blue = '#16354a', '#126d78'

    def label(x, y, s, size=10, bold=False, color=navy, align='left'):
        fig.text(x, y, s, family='Microsoft YaHei', fontsize=size, color=color,
                 weight='bold' if bold else 'normal', va='center', ha=align)

    def band(y, color):
        fig.add_artist(Rectangle((.065, y-.014), .87, .028, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none'))

    best = max(table, key=lambda row: row['accuracy'])
    fast = max(table, key=lambda row: row['itr'])
    adjusted = max(table, key=lambda row: row['itr_plus_1s'])
    change = max(paired, key=lambda row: row['delta_pp'])
    label(.068,.955,'现代信号处理    /    课程任务三                                       SSVEP    /    40 类目标识别',10,True,blue)
    label(.068,.91,'延长脑电采集时间，识别能改善多少？',19,True)
    label(.068,.868,'比较不同刺激起始窗的单试次准确率和每分钟信息传输量，考察精度与等待时间的取舍。')
    label(.068,.828,'实验设计',12,True,blue)
    label(.068,.798,'S1–S35 共 35 人，固定九个后部通道，250 Hz。从刺激起点截窗，窗内独立做 6–50 Hz 带通滤波。',9)
    label(.068,.774,'每人前 3 块训练，第 4 块验证，最后 2 块测试。只用训练集标准化。各组测试同一批 2,800 条试次。',9)
    budget = '最多 50 轮'
    label(.068,.750,f'多尺度 CNN + GRU-ODE，含频率池化和可学习时间常数。各组独立训练{budget}，种子 42，验证集选权重。',9)
    band(.705, navy)
    columns = [.116,.222,.35,.481,.595,.717,.86]
    for x, s in zip(columns,['时长 (s)','最佳轮次','正确数','准确率','Macro-F1','ITR','ITR (+1 s)']):
        label(x,.705,s,9,True,'white','center')
    for i,r in enumerate(table):
        y = .677 - i*.028
        if i%2 == 0:
            band(y, '#edf4f6')
        values = [f"{r['seconds']:g}", r['epoch'], r['correct'], f"{r['accuracy']:.2%}",
                  f"{r['macro_f1']:.2%}", f"{r['itr']:.2f}", f"{r['itr_plus_1s']:.2f}"]
        for x,v in zip(columns, values):
            label(x,y,str(v),9,False,navy,'center')
    label(.068,.53,'ITR 单位为 bit/min。两种估计分别按窗长 T 和 T + 1 秒计算，后者假设额外提示与休息各 0.5 秒。',8.5)
    ax = fig.add_axes([.05,.244,.90,.272])
    ax.imshow(plt.imread(OUT/'window_effect.png'))
    ax.axis('off')
    label(.068,.226,'如何选择输入时长',12,True,blue)
    label(.068,.195,f"准确率最高的是 {best['seconds']:g} 秒（{best['accuracy']:.2%}）。从 {change['start']:g} 秒延长到 {change['end']:g} 秒增幅最大，提升 {change['delta_pp']:.2f} 个百分点。",9.5)
    label(.068,.169,f"在这两组间，35 人中 {change['improved']} 人提高、{change['tied']} 人持平、{change['decreased']} 人下降。图中阴影为按受试者重采样的 95% 区间。",9)
    label(.068,.143,f"只计采集时间时，{fast['seconds']:g} 秒的 ITR 最高。加入 1 秒开销后，最高值出现在 {adjusted['seconds']:g} 秒。两者均未计推理耗时。",9)
    label(.068,.117,'短窗包含的刺激周期更少，频率相近时更难区分。更长的窗口也会降低每分钟可完成的选择次数。',9)
    label(.068,.075,'适用范围    同一批受试者跨块评价，单一种子、固定训练预算。测试块曾用于早期模型评价。',8.5,True,blue)
    label(.068,.052,'实验使用离线记录的前缀片段。ITR 为假设可缩短采集周期的估算值，不能直接视为在线系统实测速率。',8.5)
    fig.savefig(OUT/'task3.pdf', dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Recompute the window study from the three supplied checkpoints and predictions.")
    parser.add_argument("--analyze", action="store_true", help="Summarize saved runs (default)")
    parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    analyze()
    print("Wrote duration analysis to", OUT)


if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    main()
