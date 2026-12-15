"""Rebuild the paper's vector figures from the included CSVs.

Run python figures.py [eeg_fenlei_directory] in any working directory.
With a project path, refresh the input CSVs from that project first.
Requires NumPy and Matplotlib. Refreshing also uses SciPy.
"""
import csv
from pathlib import Path
import sys
import shutil
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
D=ROOT/"data"
F=ROOT/"fig"
F.mkdir(exist_ok=True)
windows=("0.5","1","2")
if len(sys.argv)>1:
    from scipy.io import loadmat
    source=Path(sys.argv[1]).resolve()
    formal=source/"results"/"task3_formal"
    for key in ("waveforms","spectra","summary"):
        shutil.copyfile(source/"results"/"task1"/f"{key}.csv",D/f"{key}.csv")
    for key in ("paired","duration_metrics","subject_accuracy"):
        shutil.copyfile(formal/f"{key}.csv",D/f"{key}.csv")
    for w in windows:
        for key in ("history","predictions"):
            shutil.copyfile(formal/f"{w}s_seed42"/f"{key}.csv",D/f"{key}_{w}s.csv")
    d=loadmat(source/"data"/"Freq_Phase.mat")
    with (D/"targets.csv").open("w",encoding="utf8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["target","frequency_hz","phase_rad"])
        writer.writerows(zip(range(1,41),d["freqs"].ravel(),d["phases"].ravel()))

def read(name):
    with (D/(name+".csv")).open(encoding="utf-8-sig",newline="") as file:
        return list(csv.DictReader(file))

def num(name):
    return np.genfromtxt(D/(name+".csv"),names=True,delimiter=",",encoding="utf-8-sig")

names=set(f.name for f in fm.fontManager.ttflist)
cn=next((n for n in ["Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","SimHei","PingFang SC"] if n in names),None)
if not cn:
    raise SystemExit("Install a Chinese font, e.g. Noto Sans CJK SC.")
navy,teal,rust,ink,grid="#204867","#087A78","#B74D1C","#182F41","#DCE4E9"
colors=[rust,navy,teal]
mpl.rcParams.update({
    "font.family":["DejaVu Sans",cn],"font.size":7.4,"pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False,"axes.grid":False,
    "axes.edgecolor":"#7B8D97","axes.linewidth":.55,"axes.axisbelow":True,
    "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"text.color":ink,
    "xtick.labelsize":6.9,"ytick.labelsize":6.9,"xtick.major.pad":2.2,
    "ytick.major.pad":2.2,"xtick.major.size":2,"ytick.major.size":2,
    "xtick.major.width":.5,"ytick.major.width":.5,"lines.linewidth":1.1,
    "legend.frameon":False,"legend.fontsize":7.1,"axes.unicode_minus":True,
    "axes.labelpad":2.5,"savefig.facecolor":"white","path.simplify":False
})
def finish(fig,name):
    fig.savefig(F/f"{name}.pdf",metadata={"Creator":"SSVEP report","CreationDate":None})
    plt.close(fig)

waves,spectra=read("waveforms"),read("spectra")
def signal(name,rows):
    n=len(rows)
    fig,axes=plt.subplots(n,2,figsize=(3.49,.465*n+.54))
    fig.subplots_adjust(left=.151,right=.982,top=1-.21/fig.get_figheight(),
                        bottom=.275/fig.get_figheight(),wspace=.31,hspace=.19)
    for i,(k,ch,tag) in enumerate(rows):
        a,b=axes[i]
        x=[r for r in waves if int(r["target"])==k and r["channel"]==ch]
        s=[r for r in spectra if int(r["target"])==k and r["channel"]==ch]
        f0=float(s[0]["stimulus_hz"])
        t=np.array([float(r["seconds"]) for r in x])
        v=np.array([float(r["amplitude"]) for r in x])
        f=np.array([float(r["hz"]) for r in s])
        p=np.array([float(r["psd"]) for r in s])
        db=10*np.log10(np.maximum(p,1e-20))
        a.plot(t,v,color=navy,lw=.54)
        a.set(xlim=(0,2),ylim=(-25,25),xticks=[0,.5,1,1.5,2],yticks=[-20,0,20])
        a.set_xticklabels(["0","0.5","1","1.5","2"])
        a.text(-.286,.5,tag,ha="center",va="center",rotation=90,
               fontsize=7.4,color=ink,fontweight="bold",transform=a.transAxes)
        b.set(xlim=(5,50),ylim=(-50,16),xticks=[5,10,20,30,40,50],yticks=[-40,-20,0])
        b.plot(f,db,lw=.64,color=teal)
        for m in [1,2,3]:
            hz=f0*m
            b.axvline(hz,lw=.55,ls=(0,(2.5,2)),color=rust)
            b.plot(hz,db[np.isclose(f,hz)][0],marker="o",ms=2.35,color=rust,markeredgewidth=0)
        for ax in (a,b):
            ax.grid(axis="y",color=grid,lw=.44)
            ax.tick_params(axis="y",labelsize=6.1,length=0)
            if i<n-1: ax.tick_params(axis="x",bottom=False,labelbottom=False)
        if i==0:
            a.set_title("时域波形（原始单位）",fontsize=7.6,pad=3)
            b.set_title("功率谱密度（dB）",fontsize=7.6,pad=3)
    axes[-1,0].set_xlabel("时间（s）",fontsize=7,labelpad=.7)
    axes[-1,1].set_xlabel("频率（Hz）",fontsize=7,labelpad=.7)
    finish(fig,name)
signal("channels",[(5,c,c) for c in ("O1","Oz","O2","Cz")])
signal("targets",[(k,"O1",f"{f} Hz") for k,f in [(1,8),(5,12),(8,15)]])

metrics=num("duration_metrics")
acc=np.loadtxt(D/"subject_accuracy.csv",skiprows=1,delimiter=",")[:,1:]*100
assert np.allclose(acc.mean(0),metrics["accuracy"]*100)
assert np.all(np.diff(acc,axis=1)>0)
fig,ax=plt.subplots(figsize=(3.49,2.42))
fig.subplots_adjust(left=.155,right=.96,top=.93,bottom=.185)
xx=np.arange(3)
for line in acc:
    ax.plot(xx,line,color="#AAC0CC",lw=.54,alpha=.88,marker="o",ms=1.9,mew=0)
avg=acc.mean(0)
ax.errorbar(xx,avg,yerr=np.array([avg-100*metrics["low"],100*metrics["high"]-avg]),
            color=teal,lw=1.8,marker="o",capsize=3,elinewidth=1.1,ms=4.5,mec="white",mew=.75)
for i,mean in enumerate(avg):
    ax.text(i+.085,mean-(1 if i!=2 else 3),f"{mean:.2f}%",fontweight="bold",
            color=teal,ha="left",va="center",fontsize=7.4,
            bbox=dict(boxstyle="round,pad=.12",fc="white",ec="none",alpha=.94))
ax.set(xlim=(-.21,2.53),xticks=xx,xticklabels=["0.5","1","2"],ylim=(0,104),
       yticks=np.arange(0,101,20),ylabel="测试准确率（%）",xlabel="输入窗长（s）")
ax.grid(axis="y",color=grid,lw=.5)
ax.legend([Line2D([0],[0],color="#92ADBF",lw=.8),Line2D([0],[0],color=teal,marker="o",ms=3.8)],
          ["单名受试者","均值及 95% 区间"],loc="lower right",borderpad=.15)
finish(fig,"subjects")

fig,axes=plt.subplots(3,1,figsize=(3.49,2.65))
fig.subplots_adjust(left=.155,right=.964,top=.85,bottom=.148,hspace=.22)
for j,(ax,w) in enumerate(zip(axes,windows)):
    d=num("history_"+w+"s")
    t=d["epoch"]
    best=int(metrics["epoch"][j])
    assert best==int(sorted(d,key=lambda r:(-r['val_acc'],r['val_loss']))[0]['epoch'])
    ax.plot(t,100*d["acc"],color=navy,lw=1,label="训练集")
    ax.plot(t,100*d["val_acc"],color=teal,lw=1.1,label="验证集")
    ax.axvline(best,color=rust,lw=.7,ls="--")
    ax.plot(best,100*d["val_acc"][best-1],"o",color=rust,ms=3.1,label="选定轮次")
    ax.set(xlim=(1,50),ylim=[(0,72),(24,100),(48,104)][j],xticks=[1,10,20,30,40,50])
    ax.set_yticks([[0,30,60],[30,60,90],[50,75,100]][j])
    ax.text(-.158,.5,w+" s",fontsize=7.6,weight="bold",rotation=90,ha="center",va="center",transform=ax.transAxes)
    ax.grid(axis="y",color=grid,lw=.5)
    ax.text(best+1.1,ax.get_ylim()[0]+(ax.get_ylim()[1]-ax.get_ylim()[0])*.21,
            str(best),color=rust,fontsize=7.3,va="center")
    if j<2: ax.tick_params(labelbottom=False,bottom=False)
axes[0].legend(loc="lower center",bbox_to_anchor=(.5,1.02),ncol=3,
               handlelength=1.5,columnspacing=1.2,handletextpad=.4,borderaxespad=.1)
axes[-1].set_xlabel("训练轮次")
finish(fig,"learning")

# Counts by absolute frequency error; never subtract numeric class IDs.
frequency=num("targets")["frequency_hz"]
assert np.allclose(np.sort(frequency),np.arange(40)*.2+8)
fig,axes=plt.subplots(3,1,figsize=(3.49,2.54))
fig.subplots_adjust(left=.173,right=.965,top=.956,bottom=.16,hspace=.24)
rows=[]
for j,(ax,w) in enumerate(zip(axes,windows)):
    d=np.loadtxt(D/("predictions_"+w+"s.csv"),delimiter=",",skiprows=1,dtype=int)
    diff=np.abs(frequency[d[:,2]-1]-frequency[d[:,3]-1])
    counts=np.bincount(np.rint(diff*5).astype(int),minlength=40)
    assert counts[0]==int(metrics["correct"][j])
    total=sum(counts[1:])
    print(w,"s adjacent",counts[1],"errors",total,"<=1 Hz",sum(counts[1:6]))
    x=np.arange(1,40)*.2
    ax.bar(x,counts[1:],width=.154,color=[rust]+[navy]*38)
    ax.set(xlim=(0,8),ylim=(0,[285,115,29][j]),xticks=np.arange(9))
    ax.set_yticks([[0,125,250],[0,50,100],[0,12,24]][j])
    ax.grid(axis="y",color=grid,lw=.45)
    ax.text(-.177,.5,w+" s",fontsize=7.6,weight="bold",rotation=90,ha="center",va="center",transform=ax.transAxes)
    ax.text(.987,.84,f"误判 {total:,} 次",fontsize=7.3,ha="right",va="center",transform=ax.transAxes)
    if j<2: ax.tick_params(labelbottom=False,bottom=False)
    for k,n in enumerate(counts):
        rows.append((w,round(k/5,1),n))
axes[-1].set_xlabel("预测与真实刺激的频率差绝对值（Hz）")
finish(fig,"errors")
with (ROOT/"analysis"/"frequency_errors.csv").open("w",newline="",encoding="utf8") as file:
    out=csv.writer(file)
    out.writerow(["seconds","absolute_error_hz","count"])
    out.writerows(rows)

fig,ax=plt.subplots(figsize=(3.49,2.20))
fig.subplots_adjust(left=.163,right=.968,top=.955,bottom=.205)
overhead=np.linspace(0,3,301)
B=metrics["itr"]*metrics["seconds"]/60
cross=(2*B[1]-B[2])/(B[2]-B[1])
print("Crossover at",cross,"seconds; bits/selection",B)
for j,w in enumerate(windows):
    y=60*B[j]/(float(w)+overhead)
    ax.plot(overhead,y,color=colors[j],label=w+" s",lw=1.35,ls=[":","-","--"][j])
    ax.scatter([0,1],y[[0,100]],marker=["s","o","^"][j],s=11,color=colors[j],clip_on=False,zorder=6)
    assert np.isclose(y[100],metrics["itr_plus_1s"][j])
y0=60*B[1]/(1+cross)
ax.axvline(cross,color="#7B939D",lw=.8,ls=(0,(3,2)),zorder=0)
ax.scatter(cross,y0,color="white",edgecolor=ink,lw=.75,s=19,zorder=5)
ax.annotate(f"交点 {cross:.2f} s",xy=(cross,y0),xytext=(1.68,125),ha="left",
            fontsize=7.3,arrowprops=dict(arrowstyle="-",lw=.7,color=ink))
ax.set(xlim=(0,3),ylim=(0,208),xticks=[0,.5,1,1.5,2,2.5,3],yticks=[0,50,100,150,200],
       ylabel="估算 ITR（bit/min）",xlabel="每次选择的固定额外耗时（s）")
ax.grid(axis="y",color=grid,lw=.45)
ax.legend(loc="upper right",ncol=3,handlelength=1.5,columnspacing=1.2,handletextpad=.4,borderaxespad=.2)
finish(fig,"overhead")
