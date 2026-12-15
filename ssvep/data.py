"""Course notebook cell 04, with joint training across subjects."""
import os
import numpy as np
from scipy.io import loadmat
import torch
from pathlib import Path

FS, SECONDS, DELAY = 250, 2., 0.
CHANNELS = 'PZ PO5 PO3 POz PO4 PO6 O1 Oz O2'.split()

from scipy.signal import butter, sosfiltfilt

BANDPASS = butter(4, (6, 50), btype="bandpass", fs=FS, output="sos")


def preprocess(x, bandpass):
    """Filter only inside each already cropped trial."""
    return sosfiltfilt(BANDPASS, x, axis=-1).copy() if bandpass else x


def load(root, subject=1):
    global data, names, freqs, phases
    data = loadmat(root/f'S{subject}.mat')['data']
    meta = loadmat(root/'Freq_Phase.mat')
    freqs, phases = meta['freqs'].ravel(), meta['phases'].ravel()
    names = [line.split()[-1] for line in (root/'64-channels.loc').read_text().splitlines() if line.strip()]
    assert data.shape == (64,1500,40,6) and np.isfinite(data).all()
    assert len(names)==64 and len(freqs)==len(phases)==40
    assert [names.index(c) for c in CHANNELS]==[47,53,54,55,56,57,60,61,62]


def get_trial(target, block, channels=None, seconds=None, delay=None):
    """取刺激期内的片段；target与block使用从1开始的公开编号。"""
    channels = CHANNELS if channels is None else channels
    seconds = SECONDS if seconds is None else seconds
    delay = DELAY if delay is None else delay
    lookup = {name.upper(): i for i, name in enumerate(names)}
    if len(set(s.upper() for s in channels)) != len(channels):
        raise ValueError('通道不能重复')
    indices = [lookup[name.upper()] for name in channels]
    start, n = round((0.5 + delay) * FS), round(seconds * FS)
    if not (1 <= target <= 40 and 1 <= block <= 6 and delay >= 0 and n >= 32 and start + n <= 1375):
        raise ValueError('目标1..40、实验块1..6；片段至少32点且必须位于5秒刺激期内')
    return data[indices, start:start+n, target-1, block-1]



ROOT = Path(os.environ.get("SSVEP_DATA_DIR", Path(__file__).resolve().parents[1] / "data")).expanduser().resolve()


def split(seconds=2, device="cpu", subjects=(1,), bandpass=False):
    """Rows are ordered by subject, then block, then target."""
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("Expected unique subject IDs")
    blocks = ((1, 2, 3), (4,), (5, 6))
    raw = [np.empty((len(subjects)*len(group)*40, 9, round(seconds*FS)))
           for group in blocks]
    for i, subject in enumerate(subjects):
        load(ROOT, subject)
        for dest, group in zip(raw, blocks):
            trials = np.stack([get_trial(k, j, seconds=seconds) for j in group
                               for k in range(1, 41)])
            dest[i*len(trials):(i+1)*len(trials)] = preprocess(trials, bandpass)

    mean = raw[0].mean((0, 2), keepdims=True)
    std = raw[0].std((0, 2), keepdims=True)
    assert (std > 0).all()
    sets = [(torch.tensor((x-mean)/std, dtype=torch.float32, device=device),
             torch.arange(40, device=device).repeat(len(x)//40)) for x in raw]
    return sets, torch.tensor(np.stack((mean, std)))
