"""Read-only audit of EEG data, checkpoint inference and saved outputs (CPU).

From the project root, after installing requirements.txt:
    python verify_ssvep.py
Use --tables-only to check predictions and metrics without raw EEG.
"""
import csv
import os
import sys
from pathlib import Path
from math import log2

sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
import torch
import torchdiffeq

if not __debug__:
    raise RuntimeError("Use Python without -O to enable all checks.")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ssvep.model import CNNGRUODE

RESULTS = ROOT / "results"
DATA = Path(os.environ.get("SSVEP_DATA_DIR", ROOT / "data")).expanduser().resolve()
FORMAL = RESULTS / "task3_formal"
CHANNELS = "PZ PO5 PO3 POz PO4 PO6 O1 Oz O2".split()
WINDOWS = (0.5, 1, 2)
SUBJECTS = list(range(1,36))
KEYS = [(s,b,t) for s in SUBJECTS for b in (5,6) for t in range(1,41)]
Y = np.array([t for s,b,t in KEYS])


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_values(record, **numbers):
    for k,v in numbers.items():
        np.testing.assert_allclose(float(record[k]), v, atol=1e-10, rtol=1e-9, err_msg=k)


def predictions(records, key="prediction"):
    ids = [(int(r["subject"]),int(r["block"]),int(r["target"])) for r in records]
    assert ids == KEYS, "Unexpected key order, duplicate, or missing test trial"
    p = np.array([int(r[key]) for r in records])
    assert np.all((p>=1) & (p<=40))
    return p


def scores(p, seconds):
    y = Y[:len(p)]
    cm = np.bincount((y-1)*40+p-1, minlength=1600).reshape(40,40)
    a = float((p==y).mean())
    f = np.mean([2*np.sum((y==k)&(p==k))/(np.sum(y==k)+np.sum(p==k))
                 for k in range(1,41)])
    bits = 0 if a <= 1/40 else log2(40)+a*log2(a)
    if 1/40 < a < 1:
        bits += (1-a)*log2((1-a)/39)
    return cm, a, f, 60*bits/seconds


def signal_check(mat, names, frequencies):
    task = RESULTS / "task1"
    records = rows(task / "summary.csv")
    assert [(int(r["target"]),r["channel"]) for r in records] == [
        (5,"O1"),(5,"Oz"),(5,"O2"),(5,"Cz"),(1,"O1"),(8,"O1")]
    f = np.fft.rfftfreq(500, 1/250)
    window = np.hanning(501)[:-1]
    waves, spectra = rows(task/"waveforms.csv"), rows(task/"spectra.csv")
    assert (len(waves),len(spectra)) == (3000,1506)
    traces = []
    for i,r in enumerate(records):
        k, c = int(r["target"]),r["channel"]
        f0 = frequencies[k-1]
        x = mat[names.index(c),125:625,k-1,0]
        traces.append(x)
        p = abs(np.fft.rfft((x-x.mean())*window))**2/(250*np.sum(window**2))
        p[1:-1] *= 2
        band = (f>=8)&(f<=16)
        bg = p[(abs(f-f0)>=1)&(abs(f-f0)<=2)].mean()
        j = int(2*f0)
        assert r["subject"]=="S1" and int(r["block"])==1
        check_values(r, stimulus_hz=f0, std=x.std(), peak_8_16=f[band][p[band].argmax()],
                     psd_1f=p[j], psd_2f=p[2*j], psd_3f=p[3*j], background=bg,
                     contrast_db=10*np.log10(p[j]/bg))
        for entries,field,expected in [(waves,"amplitude",x),(spectra,"psd",p)]:
            group = entries[i*len(expected):(i+1)*len(expected)]
            assert all(int(q["target"])==k and q["channel"]==c for q in group)
            np.testing.assert_allclose([float(q[field]) for q in group], expected, atol=1e-11)
    print("S1 block 1: 3000 waveform values, 1506 PSD values and 6 summaries verified")
    print("O1, Oz, O2, Cz correlation matrix at 12 Hz:\n", np.corrcoef(traces[:4]).round(4))


def read_data():
    names = [row.split()[-1] for row in (DATA/"64-channels.loc").read_text().splitlines() if row.strip()]
    assert len(set(names)) == 64
    idx = [names.index(c) for c in CHANNELS]
    meta = loadmat(DATA/"Freq_Phase.mat")
    freq, phase = [meta[k].ravel() for k in ("freqs","phases")]
    np.testing.assert_allclose(np.sort(freq), np.arange(40)*.2+8)
    assert len(phase)==40 and np.all(np.isfinite(phase))
    assert list(freq[[0,4,7]]) == [8,12,15]
    raw = np.empty((35,6,40,9,500), dtype=np.float64)
    for i,s in enumerate(SUBJECTS):
        mat = loadmat(DATA/f"S{s}.mat",variable_names=["data"])["data"]
        assert mat.shape == (64,1500,40,6) and np.isfinite(mat).all(), s
        if s == 1:
            signal_check(mat,names,freq)
        raw[i] = mat[idx,125:625,:,:].transpose(3,2,0,1)
        del mat
        if s%5==0:
            print(f"Checked S1-S{s} of 35",flush=True)
    return raw,freq,phase


def preprocess(raw,sec,ck):
    n = round(250*sec)
    sos = butter(4,[6,50],fs=250,btype="bandpass",output="sos")
    groups = []
    for blocks in (slice(0,3),slice(3,4),slice(4,6)):
        part = raw[:,blocks,:,:,:n].reshape(-1,9,n)
        filt = np.empty_like(part)
        for i in range(0,len(part),120):
            filt[i:i+120] = sosfiltfilt(sos,part[i:i+120],axis=-1)
        if not groups:
            mean = filt.mean((0,2),keepdims=True)
            std = filt.std((0,2),keepdims=True)
            stats = np.stack((mean,std))
            np.testing.assert_allclose(stats,ck["stats"].numpy(),atol=1e-10,rtol=1e-9)
            print(f"{sec:g}s train-only stats max difference: {abs(stats-ck['stats'].numpy()).max():.3g}")
            groups.append(None)
        else:
            groups.append(torch.from_numpy(((filt-mean)/std).astype("float32")))
    return groups[1:]


def audit_tables():
    table = rows(FORMAL/"duration_metrics.csv")
    paired = rows(FORMAL/"paired.csv")
    individual = rows(FORMAL/"subject_accuracy.csv")
    assert len(table)==3 and len(paired)==2 and len(individual)==35
    draws = np.random.default_rng(42).integers(35,size=(10000,35))
    saved = {}
    for j,sec in enumerate(WINDOWS):
        folder = FORMAL/f"{sec:g}s_seed42"
        hist = rows(folder/"history.csv")
        assert [int(r["epoch"]) for r in hist] == list(range(1,51))
        best = max(hist,key=lambda r:(float(r["val_acc"]),-float(r["val_loss"])))
        epoch = int(best["epoch"])
        p = predictions(rows(folder/"predictions.csv"))
        cm,a,f,itr = scores(p,sec)
        np.testing.assert_array_equal(cm,np.loadtxt(folder/"confusion.csv",delimiter=","))
        check_values(rows(folder/"metrics.csv")[0],epoch=epoch,seed=42,seconds=sec,
                     accuracy=a,macro_f1=f,itr=itr)
        per = (Y==p).reshape(35,80).mean(1)
        lo,hi = np.percentile(per[draws].mean(1),[2.5,97.5])
        check_values(table[j],seconds=sec,epoch=epoch,val_accuracy=float(best["val_acc"]),
                     total=len(Y),correct=sum(p==Y),accuracy=a,macro_f1=f,itr=itr,
                     itr_plus_1s=itr*sec/(sec+1),low=lo,high=hi)
        by_person = rows(folder/"subjects.csv")
        assert len(by_person)==35
        for i,subject in enumerate(SUBJECTS):
            _,a1,f1,rate = scores(p[i*80:(i+1)*80],sec)
            check_values(by_person[i],subject=subject,accuracy=a1,macro_f1=f1,itr=rate)
            check_values(individual[i],subject=subject,**{f"{sec:g}s":a1})
        print(f"CSV {sec:g}s  best={epoch}  correct={sum(p==Y)}/2800  acc={a:.4%}  "
              f"macro-F1={f:.4%}  ITR={itr:.2f}  ITR(+1s)={itr*sec/(sec+1):.2f}")
        if j:
            delta = per-prev
            lower,upper = np.percentile(delta[draws].mean(1)*100,[2.5,97.5])
            check_values(paired[j-1],start=WINDOWS[j-1],end=sec,delta_pp=100*delta.mean(),
                         low_pp=lower,high_pp=upper,improved=sum(delta>0),
                         decreased=sum(delta<0),tied=sum(delta==0))
            print(f"  paired improvement {delta.mean()*100:.2f} pp, 95% CI [{lower:.2f}, {upper:.2f}], "
                  f"{sum(delta>0)}/35 improved")
        prev = per
        saved[sec] = (p,best)
    old = RESULTS/"task2"
    if (old/"comparison_trials.csv").is_file() and (old/"comparison.csv").is_file():
        comparison = rows(old/"comparison_trials.csv")
        report = {(r["scope"],r["method"]):r for r in rows(old/"comparison.csv")}
        print("Comparison table checks from stored predictions only:")
        for method in ("spectrum","cca","fbcca","CNN+GRU-ODE"):
            p = predictions(comparison,method)
            if method=="CNN+GRU-ODE":
                np.testing.assert_array_equal(p,saved[2][0])
            for s in range(36):
                part = p if not s else p[80*(s-1):80*s]
                cm,a,f,itr = scores(part,2)
                check_values(report[("all" if not s else f"S{s}",method)],correct=cm.trace(),n=len(part),
                             accuracy=a,macro_f1=f,itr_bits_min=itr)
                if not s:
                    print(f"  {method}: {cm.trace()}/{len(part)} = {a:.4%}")
    return saved


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
          f"PyTorch {torch.__version__}, torchdiffeq {torchdiffeq.__version__} (CPU)")
    saved = audit_tables()
    raw,freq,phase = read_data()
    previous = None
    differences = []
    for sec in WINDOWS:
        p,best = saved[sec]
        ck = torch.load(ROOT/"checkpoint"/f"GRUODE_{sec:g}s.pth",map_location="cpu",weights_only=True)
        config = {k:v for k,v in ck.items() if k not in {"weights","epoch","seconds","stats"}}
        assert previous is None or config == previous
        previous = config
        assert ck["subjects"]==SUBJECTS and ck["channels"]==CHANNELS and ck["seed"]==42
        assert ck["epoch"]==int(best["epoch"]) and ck["seconds"]==sec
        assert ck["bandpass"] and ck["frequency_pool"] and ck["learn_tau"] and ck["multiscale"]
        weights = ck["weights"]
        for name,value in (("freqs",freq),("phases",phase)):
            np.testing.assert_array_equal(weights["frequency_pool."+name].numpy(),value.astype("float32"))
        model = CNNGRUODE(step=ck["step"],tau=ck["tau"],multiscale=ck["multiscale"],
                          dropout=ck["dropout"],learn_tau=ck["learn_tau"],references=(freq,phase))
        model.load_state_dict(weights,strict=True)
        model.eval()
        val,test = preprocess(raw,sec,ck)
        assert (len(val),len(test))==(1400,2800)
        def logits(x,batch_size):
            pred = torch.cat([model(chunk)[0] for chunk in x.split(batch_size)])
            assert pred.shape==(len(x),40) and torch.isfinite(pred).all()
            return pred
        v = logits(val,256)
        truth = torch.arange(40).repeat(35)
        va = (v.argmax(1)==truth).sum().item()/len(truth)
        vl = torch.nn.functional.cross_entropy(v,truth).item()
        hist_count = round(float(best["val_acc"])*len(val))
        print(f"{sec:g}s validation: {round(va*len(val))}/1400 (history {hist_count}/1400), "
              f"loss {vl:.7f} (history {float(best['val_loss']):.7f})")
        if round(va*len(val)) != hist_count or abs(vl-float(best["val_loss"]))>1e-4:
            differences.append(f"{sec:g}s validation")
            top = v.topk(2,dim=1)
            margin = top.values[:,0]-top.values[:,1]
            for i in margin.argsort()[:3].tolist():
                print(f"  close call S{i//40+1} block 4 target {i%40+1}: top-2 "
                      f"{(top.indices[i]+1).tolist()} margin {margin[i]:.7f}")
        outputs = logits(test,128)
        yhat = outputs.argmax(1).numpy()+1
        _,acc,f1,rate = scores(yhat,sec)
        print(f"{sec:g}s test: {sum(yhat==Y)}/2800 correct, {sum(yhat!=p)} differences from saved predictions, "
              f"acc={acc:.4%} macro-F1={f1:.4%} ITR={rate:.2f}",flush=True)
        if np.any(yhat!=p):
            differences.append(f"{sec:g}s test")
            for i in np.flatnonzero(yhat!=p)[:10]:
                margin = float(outputs[i,yhat[i]-1]-outputs[i,p[i]-1])
                print(f"  (subject,block,target)={KEYS[i]} saved={p[i]} CPU={yhat[i]} margin={margin:.7f}")
        archive = FORMAL/f"{sec:g}s_seed42"/"trajectory.npy"
        if archive.exists():
            h = np.load(archive,mmap_mode="r",allow_pickle=False)
            assert h.shape == (round(250*sec)//2,2800,32)
            archived = []
            for start in range(0,2800,128):
                seq = torch.from_numpy(h[:,start:start+128].copy())
                pooled = torch.cat([seq.mean(0),seq.amax(0)],dim=1)
                archived.append(model.head(pooled)+model.frequency_pool(seq))
            pred = torch.cat(archived).argmax(1).numpy()+1
            print(f"  Stored trajectory + CPU classification head: {sum(pred!=p)} differences")
            if np.any(pred!=p):
                differences.append(f"{sec:g}s trajectory")
    if differences:
        print("Review numerical differences:", ", ".join(differences))
    else:
        print("All validation counts and test predictions match.")
    print("Completed all three CPU evaluations without retraining.")
    if any(item.endswith((" test", " trajectory")) for item in differences):
        raise SystemExit("Test predictions differ from archived outputs.")


if __name__=="__main__":
    if "--tables-only" in sys.argv:
        audit_tables()
    else:
        run()
