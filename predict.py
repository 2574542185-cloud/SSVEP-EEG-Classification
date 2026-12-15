"""使用训练保存的 权重文件 对单条原始 EEG 做 40 分类。"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from ssvep import data
from ssvep.model import CNNGRUODE


@torch.inference_mode()
def predict(model, eeg, stats):
    """只接收 EEG 和训练集统计量，返回从 1 开始的目标编号。"""
    mean, std = stats
    x = torch.as_tensor(eeg, dtype=torch.float64)
    x = ((x.unsqueeze(0) - mean) / std).float()
    if not x.isfinite().all():
        raise ValueError("EEG 或标准化参数异常")
    logits, _ = model(x.to(next(model.parameters()).device))
    return logits.argmax(dim=1).item() + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="权重文件 路径")
    parser.add_argument("--input", type=Path, help="已截窗的原始 EEG，形状为 9 × T 的 .npy")
    parser.add_argument("--subject", type=int, choices=range(1, 36), default=1)
    parser.add_argument("--block", type=int, help="S1 实验块，默认 5")
    parser.add_argument("--target", type=int, help="S1 目标编号，仅用于取样，默认 1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.input and (args.block is not None or args.target is not None):
        parser.error("--input 不能与 --block 或 --target 同时使用")
    if not args.weights.is_file():
        parser.error(f"找不到权重文件 {args.weights}")

    torch.set_num_threads(1)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    if ckpt.get("kind") != "gruode" or ckpt.get("channels") != data.CHANNELS:
        parser.error("请选择九通道 CNN + GRU-ODE 的 权重文件")
    references = None
    if ckpt.get("frequency_pool", False):
        references = (ckpt["weights"]["frequency_pool.freqs"],
                      ckpt["weights"]["frequency_pool.phases"])
    model = CNNGRUODE(step=ckpt["step"], tau=ckpt["tau"],
                      learn_tau=ckpt.get("learn_tau", False), references=references,
                      multiscale=ckpt.get("multiscale", False),
                      dropout=ckpt.get("dropout", 0.0))
    model.load_state_dict(ckpt["weights"])
    model.to(args.device).eval()

    seconds = ckpt["seconds"]
    if args.input:
        eeg = np.load(args.input, allow_pickle=False)
        freqs = loadmat(data.ROOT / "Freq_Phase.mat")["freqs"].ravel()
    else:
        block = 5 if args.block is None else args.block
        target = 1 if args.target is None else args.target
        if not (1 <= block <= 6 and 1 <= target <= 40):
            parser.error("S1 实验块范围为 1–6，目标范围为 1–40")
        data.load(data.ROOT, args.subject)
        eeg = data.get_trial(target, block, seconds=seconds)
        freqs = data.freqs

    expected = (len(data.CHANNELS), round(seconds * data.FS))
    if eeg.shape != expected:
        parser.error(f"权重要求 EEG 形状为 {expected}，实际为 {eeg.shape}")
    eeg = data.preprocess(eeg, ckpt.get("bandpass", False))
    result = predict(model, eeg, ckpt["stats"])
    print(f"预测目标 {result}，刺激频率 {freqs[result - 1]:.1f} Hz")
    if not args.input:
        print(f"S{args.subject} Block {block}，真实目标 {target}")


if __name__ == "__main__":
    main()
