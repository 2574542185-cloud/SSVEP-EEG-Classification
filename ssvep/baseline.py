"""九通道、2 秒 SSVEP 传统基线，供项目 compare.py 调用。

据课程包《SSVEP课堂演示.ipynb》第 04、09–12 节提取。
取样和评分函数沿用课程代码。数据载入接口取自本项目 ssvep/data.py，
并兼容字符串路径。默认通道、时长与课程 results/nine_channels_2s.csv 一致。
课程 FBCCA 为教学设置。这里只对给定脑电片段离线评分，不读取预测结果。
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

FS, SECONDS, DELAY = 250, 2.0, 0.0
CHANNELS = "PZ PO5 PO3 POz PO4 PO6 O1 Oz O2".split()


def load(root, subject=1):
    global data, names, freqs, phases
    root = Path(root)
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


# 课程第 09 节  共用工具
# ===== 可调整参数：以下三种算法共用 =====
HARMONICS = 3  # 参考信号与功率评分的谐波数；至少1，且max(freqs)*HARMONICS < FS/2
# 修改本格参数后重跑本格，再重跑预测或评价单元格。
def centered_basis(x):
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(x.T, full_matrices=False)
    keep = s > max(x.shape)*np.finfo(float).eps*s[0] if len(s) and s[0] > 0 else np.zeros(len(s), bool)
    return u[:, keep]


def correlation(qx, qy):
    if not qx.shape[1] or not qy.shape[1]:
        return 0.0
    return float(np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False)[0], 0, 1))


REFERENCE_CACHE = {}


def references(n):
    key = (n, FS, HARMONICS, tuple(freqs))
    if key not in REFERENCE_CACHE:
        time = np.arange(n) / FS
        REFERENCE_CACHE[key] = [centered_basis(np.array([
            fn(2*np.pi*h*f0*time) for h in range(1, HARMONICS+1) for fn in [np.sin, np.cos]
        ])) for f0 in freqs]
    return REFERENCE_CACHE[key]


# 课程第 10 节  候选频率与谐波的功率评分
# ===== 可调整参数 =====
POWER_USE_HANN = True       # True：Hann窗；False：矩形窗
POWER_HARMONIC_DECAY = 1.0  # 谐波权重1/h^指数；0为等权，1为当前默认
# 谐波数HARMONICS在算法共用工具单元格顶部设置。


def spectrum_scores(x):
    time = np.arange(x.shape[1]) / FS
    harmonics = np.arange(1, HARMONICS+1)
    fourier = np.exp(-2j*np.pi*freqs[:, None, None]*harmonics[None, :, None]*time[None, None, :])
    z = np.einsum('khn,cn->khc', fourier, x*(np.hanning(x.shape[1]) if POWER_USE_HANN else np.ones(x.shape[1])), optimize=True)
    return (np.abs(z)**2 / harmonics[None, :, None]**POWER_HARMONIC_DECAY).sum(axis=1).mean(axis=1)
# 直接在40个候选频率处计算，不把相邻目标强行映射到同一FFT频点。


# 课程第 11 节  标准 CCA
# 本单元格无独立调参项；谐波数HARMONICS在算法共用工具单元格顶部设置。

def cca_scores(x):
    q = centered_basis(x)
    return np.array([correlation(q, reference) for reference in references(x.shape[1])])
# 正余弦成对构造，允许相位变化；标准CCA不需要标签训练。


# 课程第 12 节  FBCCA 与预测接口
# ===== 可调整参数 =====
FBCCA_BANDS = [(8., 90.), (16., 90.), (24., 90.)]  # 各子带(低截止, 高截止)，Hz
FBCCA_FILTER_ORDER = 4       # Butterworth滤波器阶数，正整数
FBCCA_WEIGHT_EXPONENT = 1.25 # 子带m的权重：m**(-指数) + 偏置
FBCCA_WEIGHT_OFFSET = 0.25
# 必须0 < 低截止 < 高截止 < FS/2；谐波数在算法共用工具单元格设置。


def fbcca_scores(x):
    scores = np.zeros(len(freqs))
    for m, band in enumerate(FBCCA_BANDS, start=1):
        if not 0 < band[0] < band[1] < FS / 2:
            raise ValueError('滤波频带必须满足0 < 低截止 < 高截止 < FS/2')
        sos = butter(FBCCA_FILTER_ORDER, band, btype='bandpass', fs=FS, output='sos')
        filtered = sosfiltfilt(sos, x, axis=1)
        scores += (m**(-FBCCA_WEIGHT_EXPONENT) + FBCCA_WEIGHT_OFFSET) * cca_scores(filtered)**2
    return scores
# 子带和Butterworth滤波器是教学设置，不是原论文的完整复现。
# 零相位滤波只使用已选片段，属于离线处理。


SCORERS = {'spectrum': spectrum_scores, 'cca': cca_scores, 'fbcca': fbcca_scores}


def predict(x, method):
    """只有脑电和方法名作为输入，不接收当前试次的真实目标标签。"""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] < 32 or not np.isfinite(x).all():
        raise ValueError('输入应为有限数值的通道×采样点矩阵，至少32点')
    if max(freqs)*HARMONICS >= FS/2:
        raise ValueError('谐波超过奈奎斯特频率')
    scores = SCORERS[method](x - x.mean(axis=1, keepdims=True))
    return int(np.argmax(scores)) + 1, scores
