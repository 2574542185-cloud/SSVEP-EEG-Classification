"""Individual changes between FBCCA and CNN+GRU-ODE on paired 2 s trials."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

root = Path(__file__).resolve().parent
with (root/'data'/'comparison_trials.csv').open(encoding='utf-8-sig',newline='') as f:
    rows = list(csv.DictReader(f))
obs = {(int(r['subject']),int(r['block']),int(r['target'])):
       (int(r['fbcca']),int(r['CNN+GRU-ODE'])) for r in rows}
assert len(rows)==len(obs)==2800
values = []
for i in range(1,36):
    cm = np.asarray([[int(p==k) for p in obs[i,b,k]]
                     for b in (5,6) for k in range(1,41)])
    n, m = cm.sum(axis=0).tolist()
    values.append([i,n,m,1.25*(m-n)])
values.sort(key=lambda t: (t[-1],t[0]))
with (root/'analysis'/'subject_gain.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['subject','fbcca_correct','cnn_correct','gain_pp'])
    w.writerows(values)
diff = np.array([r[-1] for r in values])
print('min / median / mean / max (pp)',diff[0],np.median(diff),np.mean(diff),diff[-1])
fonts={f.name for f in fm.fontManager.ttflist}
cn=next(n for n in ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei','PingFang SC'] if n in fonts)
teal,navy,gray,rust='#087A78','#204867','#647684','#B74D1C'
mpl.rcParams.update({'font.family':['DejaVu Sans',cn],'pdf.fonttype':42,
 'axes.labelcolor':navy,'text.color':navy,'axes.edgecolor':'#8195A2','axes.linewidth':.5,
 'xtick.color':navy,'ytick.color':navy,'xtick.labelsize':6.6,'ytick.labelsize':7,
 'axes.spines.top':False,'axes.spines.right':False,'font.size':7.4})
fig,ax=plt.subplots(figsize=(3.49,2.23))
fig.subplots_adjust(left=.145,right=.982,top=.927,bottom=.215)
x=np.arange(1,36)
ax.set_axisbelow(True)
ax.grid(axis='y',lw=.44,color='#D9E4E8')
ax.axhline(0,color=navy,lw=.7)
ax.bar(x,diff,color=np.where(diff<0,rust,teal),width=.72)
ax.scatter(x[diff==0],diff[diff==0],color=gray,s=8,zorder=4,linewidths=0)
ax.axhline(diff.mean(),ls=(0,(3.3,2.5)),color=navy,lw=.9)
ax.text(1,13.55,f'平均提高 {diff.mean():.2f} 个百分点',fontsize=7.0,color=navy)
ax.text(1,48.5,f'主模型准确率更高 {np.count_nonzero(diff>0)} 人',fontsize=7.3,color=teal)
ax.text(1,40,f'两者持平 {np.count_nonzero(diff==0)} 人',fontsize=7.3,color=gray)
ax.text(1,31.5,f'FBCCA 准确率更高 {np.count_nonzero(diff<0)} 人',fontsize=7.3,color=rust)
ax.set(ylim=(-6,55),yticks=[0,10,20,30,40,50],xlim=(.18,35.82),
       xticks=[1,5,10,15,20,25,30,35],xlabel='受试者序位（按差值从小到大排列）',ylabel='准确率差值（百分点）')
ax.tick_params(length=2,pad=2,width=.5)
ax.yaxis.labelpad=2
ax.xaxis.labelpad=3
fig.savefig(root/'fig'/'paired_gain.pdf',metadata={'CreationDate':None})
plt.close(fig)
