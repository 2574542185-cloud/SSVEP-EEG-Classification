"""Read saved runs only, without training or inference."""
import csv
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram
from . import data as b

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42})


def export(fig,path):
    fig.tight_layout()
    for suffix in ('.png','.pdf'):
        fig.savefig(str(path)+suffix,dpi=180)
    plt.close(fig)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,records):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def signals(out):
    """课程任务一：只使用 S1 第一块，不读取模型权重。"""
    out.mkdir(parents=True, exist_ok=True)
    if not hasattr(b, 'data'):
        b.load(b.ROOT)
    groups = [
        ('channels', 'Fixed target 5 (12 Hz)', [(5, c) for c in ('O1', 'Oz', 'O2', 'Cz')]),
        ('targets', 'Fixed channel O1', [(k, 'O1') for k in (1, 5, 8)]),
    ]
    samples, spectra, summary = [], [], []
    traces = {}
    for _, _, pairs in groups:
        for k, c in pairs:
            if (k, c) in traces:
                continue
            x = b.get_trial(k, 1, [c], seconds=2, delay=0)[0]
            t = np.arange(len(x)) / b.FS
            f, p = periodogram(x, fs=b.FS, window='hann', detrend='constant',
                               scaling='density', nfft=len(x))
            f0 = float(b.freqs[k-1])
            db = 10 * np.log10(p.clip(1e-20))
            traces[k, c] = (t, x, f, db, f0)
            meta = dict(subject='S1', block=1, target=k, channel=c, stimulus_hz=f0)
            samples.extend(dict(**meta, seconds=s, amplitude=v) for s, v in zip(t, x))
            spectra.extend(dict(**meta, hz=hz, psd=v) for hz, v in zip(f, p))
            band = (f >= 8) & (f <= 16)
            row = dict(**meta, std=x.std(), peak_8_16=f[band][p[band].argmax()])
            for h in (1, 2, 3):
                idx = np.flatnonzero(np.isclose(f, h*f0)).item()
                row[f'psd_{h}f'] = p[idx]
            # 排除目标频点和紧邻频点，记录两侧局部背景的平均功率谱密度。
            distance = np.abs(f - f0)
            row['background'] = p[(distance >= 1) & (distance <= 2)].mean()
            row['contrast_db'] = 10*np.log10(row['psd_1f']/row['background'])
            summary.append(row)
    write(out/'waveforms.csv', samples)
    write(out/'spectra.csv', spectra)
    write(out/'summary.csv', summary)

    for name, title, pairs in groups:
        fig, axes = plt.subplots(len(pairs), 2, figsize=(11, 1.78*len(pairs)+1),
                                 sharex='col', sharey='col')
        for (left, right), (k, c) in zip(axes, pairs):
            t, x, f, db, f0 = traces[k, c]
            left.plot(t, x, color='#205b82', lw=.85)
            left.set(xlim=(0, 2), ylabel=f'{c}   #{k}\n{f0:g} Hz')
            mask = (f >= 5) & (f <= 50)
            right.plot(f[mask], db[mask], color='#205b82', lw=1)
            right.set(xlim=(5, 50), xticks=np.arange(5, 51, 5))
            for h in (1, 2, 3):
                hz = h*f0
                right.axvline(hz, color='#bb4821', lw=.9, ls='--')
                right.text(hz+.35, .95, f'{hz:g}', transform=right.get_xaxis_transform(),
                           va='top', color='#a33916', fontsize=8)
            for ax in (left, right):
                ax.grid(axis='y', alpha=.16)
                ax.margins(y=.2)
        axes[0, 0].set_title('Amplitude (raw units)', loc='left')
        axes[0, 1].set_title('PSD (dB re raw units²/Hz)    |    Dashed: f, 2f, 3f', loc='left')
        axes[-1, 0].set_xlabel('Time from stimulus onset (s)')
        axes[-1, 1].set_xlabel('Frequency (Hz)')
        fig.suptitle(f'{title}     /     S1, block 1     /     0–2 s', fontsize=13)
        export(fig, out/name)


if __name__ == '__main__':
    signals(Path(__file__).resolve().parents[1] / 'runs' / 'task1')


def dynamics(folder):
    h=np.load(folder/'trajectory.npy', mmap_mode='r')
    z=np.column_stack([h.mean(0),h.max(0)])
    z-=z.mean(0)
    pc=z@np.linalg.svd(z,full_matrices=False)[2][:2].T
    predictions = rows(folder/'predictions.csv')
    labels = np.array([int(r['target']) for r in predictions])
    subjects = np.array([int(r.get('subject', 1)) for r in predictions])
    blocks = np.array([int(r['block']) for r in predictions])
    np.savetxt(folder/'pca.csv',np.c_[subjects,blocks,labels,pc],
               delimiter=',',header='subject,block,target,pc1,pc2',comments='')
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    t=.002+.008*np.arange(len(h))
    ax[1].scatter(*pc.T,c='lightgrey',s=10)
    lines=[t]
    for k in (1,5,8):
        mask=labels==k
        y=h[:,mask,0].mean(1)
        lines.append(y)
        ax[0].plot(t,y,label=f'#{k}')
        ax[1].scatter(*pc[mask].T,label=f'#{k}')
    np.savetxt(folder/'hidden.csv',np.array(lines).T,delimiter=',',header='seconds,target1,target5,target8',comments='')
    ax[0].set(xlabel='Time (s)',ylabel='Hidden unit 1, trial mean')
    ax[1].set(xlabel='PC1',ylabel='PC2')
    for a in ax:
        a.legend()
    export(fig,folder/'dynamics')


def report(out):
    out.mkdir(exist_ok=True,parents=True)

    for file in out.glob('*/history.csv'):
        d=np.genfromtxt(file,delimiter=',',names=True,ndmin=1)
        fig,axes=plt.subplots(1,2,figsize=(8,3))
        for a,key in zip(axes,['loss','acc']):
            for prefix,label in [('','Train'),('val_','Validation')]:
                a.plot(d['epoch'],d[prefix+key],label=label)
            a.set(xlabel='Epoch',ylabel=key)
            a.legend()
        export(fig,file.parent/'learning')
    records=[]
    for file in sorted(out.glob('*/metrics.csv')):
        folder=file.parent
        records.extend(rows(file))
        matrix=np.zeros((40,40),int)
        for r in rows(folder/'predictions.csv'):
            matrix[int(r['target'])-1,int(r['prediction'])-1]+=1
        np.savetxt(folder/'confusion.csv',matrix,fmt='%d',delimiter=',')
        fig,a=plt.subplots(figsize=(5,4))
        im=a.imshow(matrix,extent=(.5,40.5,40.5,.5),cmap='Blues',vmin=0,vmax=max(2, matrix.max()))
        a.set(xlabel='Predicted target',ylabel='True target',title=folder.name)
        fig.colorbar(im, ax=a)
        export(fig,folder/'confusion')
        if (folder/'trajectory.npy').exists():
            dynamics(folder)
    if not records:
        return
    write(out/'all.csv',records)
    summary=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for sec in sorted({float(r['seconds']) for r in records}):
        sample=[r for r in records if float(r['seconds'])==sec]
        row=dict(seconds=sec,n=len(sample))
        for key in ('accuracy','macro_f1','itr','ms','params'):
            values=[float(r[key]) for r in sample]
            row[key]=np.mean(values)
            row[key+'_sd']=np.std(values,ddof=1) if len(values)>1 else ''
        summary.append(row)
    for a,key in zip(axes,['accuracy','itr']):
        a.plot([r['seconds'] for r in summary],[r[key] for r in summary],'.-')
        a.set(xlabel='Window (s)',ylabel='Accuracy' if key=='accuracy' else 'ITR (bits/min)')
    export(fig,out/'duration')
    write(out/'summary.csv',summary)

