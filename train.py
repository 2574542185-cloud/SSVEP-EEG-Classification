"""Train CNN + GRU-ODE on S1-S35. Use --check for diagnostics without training."""
import argparse
import math
from datetime import datetime
from pathlib import Path

import torch
from ssvep import data
from ssvep.model import CNNGRUODE, DT

# 训练默认参数，命令行传参优先
LR = 1e-3             # AdamW 峰值学习率
BATCH_SIZE = 64       # 每批训练试次数
WEIGHT_DECAY = 1e-4   # AdamW 权重衰减
EPOCHS = 200          # 最大训练轮数
PATIENCE = 25         # 验证集连续多少轮未改善后早停
WARMUP = 5            # 线性预热轮数，此后余弦衰减
DROPOUT = 0.15
FREQUENCY_POOL = True
LEARN_TAU = True
SUBJECTS = list(range(1, 36))
SECONDS = [2.0]       # EEG 输入时长（秒）
SEEDS = [42]          # 随机种子
STEP = DT             # RK4 步长，默认 0.008 秒
TAU = 0.04            # GRU-ODE 时间常数（秒）

# 新权重存放在 runs/<时间戳>/checkpoint 下。可以使用 --name 调整文件名。
ROOT = Path(__file__).resolve().parent

CHECKPOINT_NAME = "Freq_GRUODE_{seconds:g}s_seed{seed}.pth"


def checkpoint_path(args, seconds, seed, run_time, checkpoint_dir):
    """生成权重文件名，已有同名文件时追加编号。"""
    name = args.name.format(seconds=seconds, seed=seed, tau=args.tau,
                            step=args.step, epochs=args.epochs, time=run_time)
    if (not name.strip() or name.endswith((" ", ".")) or Path(name).is_reserved()
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)):
        raise ValueError("请填写合法的文件名，不要包含目录")
    if not name.lower().endswith((".pt", ".pth")):
        name += ".pth"
    path = checkpoint_dir / name
    candidate = path
    index = 2
    while True:
        try:
            # 在首轮训练前独占文件名，避免同时启动的任务覆盖彼此的最佳权重。
            candidate.touch(exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
            index += 1


def build_model(args):
    references = (data.freqs, data.phases) if args.frequency_pool else None
    return CNNGRUODE(args.step, args.tau, args.multiscale, args.dropout,
                     args.learn_tau, references).to(args.device)


def check(sets, args):
    torch.manual_seed(args.seeds[0])
    model = build_model(args).eval()
    x, y = sets[0]
    x = x[:args.batch_size].requires_grad_()
    logits, trajectory = model(x)
    assert logits.shape == (len(x), 40)
    assert trajectory.shape == (x.size(-1)//2, len(x), 32)
    assert trajectory.isfinite().all() and trajectory.abs().max() <= 1.001
    torch.nn.functional.cross_entropy(logits, y[:len(x)]).backward()
    for name, p in [('input', x), *model.named_parameters()]:
        assert p.grad is not None and p.grad.isfinite().all(), name
        assert p.grad.norm() > 0, name
    with torch.no_grad():
        model.gru_ode.step *= .5
        error = (model(x)[1]-trajectory).abs().max().item()
        assert error < .01, error
    print('PASS', args.device, 'logits', tuple(logits.shape),
          'trajectory', tuple(trajectory.shape), 'RK4 half-step max error', error,
          'parameters', sum(p.numel() for p in model.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--subjects', type=int, nargs='+', default=SUBJECTS)
    parser.add_argument('--dropout', type=float, default=DROPOUT)
    parser.add_argument('--frequency-pool', action=argparse.BooleanOptionalAction, default=FREQUENCY_POOL)
    parser.add_argument('--learn-tau', action=argparse.BooleanOptionalAction, default=LEARN_TAU)
    parser.add_argument('--cosine', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--warmup', type=int, default=WARMUP)
    parser.add_argument('--validation-only', action='store_true', help='Skip final test evaluation')
    parser.add_argument('--bandpass', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--multiscale', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--lr', type=float, default=LR, help='AdamW learning rate')
    parser.add_argument('--batch-size', '--batch_size', type=int, default=BATCH_SIZE, help='Training batch size')
    parser.add_argument('--weight-decay', '--weight_decay', type=float, default=WEIGHT_DECAY, help='AdamW weight decay')
    parser.add_argument('--patience', type=int, default=PATIENCE, help='Early stopping patience')
    parser.add_argument('--name', default=CHECKPOINT_NAME,
                        help='Checkpoint filename or template: {seconds}, {seed}, {tau}, {step}, {epochs}, {time}')
    parser.add_argument('--check', action='store_true', help='Verify shapes, gradients and RK4 without training')
    parser.add_argument('--seconds', type=float, choices=[.5, 1., 2., 3., 5.],
                        nargs='+', default=SECONDS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Learning-rate schedule length')
    parser.add_argument('--stop-after', type=int, help='Epoch limit without changing the learning-rate schedule')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--step', type=float, default=STEP, help='RK4 step in seconds')
    parser.add_argument('--tau', type=float, default=TAU, help='Time constant in seconds')
    args = parser.parse_args()
    if args.stop_after is None:
        args.stop_after = args.epochs
    if args.stop_after < 1:
        parser.error('stop-after must be positive')
    if args.warmup < 0 or (args.learn_tau and not 0.01 < args.tau < 0.1):
        parser.error('Expected nonnegative warmup and 0.01 < learnable tau < 0.1')
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error('epochs, batch size and patience must be positive')
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error('Expected finite lr > 0 and weight decay >= 0')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    print("Device:", device, torch.cuda.get_device_name(device) if device.type == "cuda" else "")
    if not 0 <= args.dropout < 1 or not all(1 <= i <= 35 for i in args.subjects):
        parser.error("Expected dropout in [0,1) and subjects in 1..35")
    print("Subjects:", args.subjects, "Filter:", args.bandpass, "Multiscale:", args.multiscale, flush=True)
    if not args.check:
        from ssvep.training import fit, test
        from ssvep.plots import report
        run_time = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out = ROOT / 'runs' / run_time
        checkpoint_dir = out / "checkpoint"
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        print('Output:', out)
    for seconds in dict.fromkeys(args.seconds):
        sets, stats = data.split(seconds, args.device, args.subjects, args.bandpass)
        print('Train / validation / test:', [tuple(x.shape) for x, _ in sets])
        if args.check:
            check(sets, args)
            continue
        for seed in dict.fromkeys(args.seeds):
            try:
                checkpoint = checkpoint_path(args, seconds, seed, run_time, checkpoint_dir)
            except (KeyError, IndexError, AttributeError, ValueError) as exc:
                parser.error(f"Invalid --name: {exc}")
            print('Checkpoint:', checkpoint, flush=True)
            folder = out/f'{seconds:g}s_seed{seed}'
            folder.mkdir(parents=True)
            torch.manual_seed(seed)
            model, epoch = fit(folder, sets, stats, seed, args, checkpoint, build_model(args))
            if not args.validation_only:
                test(folder, seconds, seed, sets[2], model, epoch, args)
    if not args.check:
        report(out)


if __name__ == '__main__':
    main()

