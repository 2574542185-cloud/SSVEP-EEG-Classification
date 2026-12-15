"""SSVEP 分类网络。B 表示批量大小，T 表示原始采样点数，L 表示特征序列长度。"""
import math

import torch
from torch import nn
from torchdiffeq import odeint

DT = 2 / 250  # 两个 EEG 采样点合成一个特征点，间隔 0.008 秒


class CNNEncoder(nn.Sequential):
    """提取局部时序和跨通道特征，保留时间轴。"""

    def __init__(self):
        super().__init__(
            nn.Conv1d(9, 32, kernel_size=25, padding=12),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.AvgPool1d(kernel_size=2),
        )

    def forward(self, eeg):
        # [B, 9, T] -> [B, 32, L] -> [L, B, 32]
        features = super().forward(eeg)
        return features.permute(2, 0, 1).contiguous()


class MultiScaleCNNEncoder(nn.Module):
    """Parallel time scales, fused into 32 features per time step."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(9, 12, kernel, padding=kernel // 2, bias=False),
                nn.BatchNorm1d(12),
                nn.ELU(),
            ) for kernel in (31, 63, 125)
        ])
        self.fusion = nn.Sequential(
            nn.Conv1d(36, 32, 1, bias=False),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.AvgPool1d(2),
        )

    def forward(self, eeg):
        features = torch.cat([branch(eeg) for branch in self.branches], dim=1)
        return self.fusion(features).permute(2, 0, 1).contiguous()


class GRUODE(nn.Module):
    """用 GRU 门控方程定义 dh/dt。step 和 tau 的单位均为秒。"""

    def __init__(self, step=DT, tau=0.04, learn_tau=False):
        super().__init__()
        if not (0 < step <= DT and tau > 0):
            raise ValueError("Require 0 < step <= 0.008 and tau > 0 (seconds)")
        self.step = step
        self.fixed_tau = tau
        if learn_tau:
            if not 0.01 < tau < 0.1:
                raise ValueError("Learnable tau must start between 0.01 and 0.1 seconds")
            initial = math.log((tau - 0.01) / (0.1 - tau))
            self.tau_logits = nn.Parameter(torch.full((32,), initial))
        else:
            self.tau_logits = None
        self.gates = nn.Linear(64, 64)
        self.candidate = nn.Linear(64, 32)

    @property
    def tau(self):
        """各维度独立学习时间常数，约束在 10–100 ms。"""
        if self.tau_logits is None:
            return self.fixed_tau
        return 0.01 + 0.09 * self.tau_logits.sigmoid()

    @staticmethod
    def interpolate(features, t):
        """在相邻两个特征点间做可微线性插值，得到 u(t)。"""
        position = (t / DT).clamp(0, len(features) - 1)
        left = position.long().clamp(max=len(features) - 2)
        weight = position - left
        return torch.lerp(features[left], features[left + 1], weight)

    def rate(self, u, h, tau=None):
        """给定 u(t) 和 h(t)，只返回瞬时变化率，不修改隐状态。"""
        # 拼接输入与隐状态后，一次线性变换分别算出重置门 r 和更新门 z。
        gate_input = torch.cat((u, h), dim=-1)
        r, z = torch.sigmoid(self.gates(gate_input)).chunk(2, dim=-1)

        # 候选状态中，重置门只作用于 h，再做线性变换。
        candidate_input = torch.cat((u, r * h), dim=-1)
        h_candidate = torch.tanh(self.candidate(candidate_input))

        # 更新门越接近 1，隐状态向候选状态靠近的速度越慢。
        return (1 - z) * (h_candidate - h) / (self.tau if tau is None else tau)

    def forward(self, features):
        """输入和完整隐状态轨迹的形状均为 [L, B, 32]。"""
        # 相对时间零点为第一对采样点的中心，即刺激开始后 2 ms。
        times = torch.arange(len(features), device=features.device, dtype=features.dtype) * DT
        h0 = torch.zeros_like(features[0])
        tau = self.tau  # 每次求解只计算一次，所有 RK4 子步共享梯度。

        def dynamics(t, h):
            u = self.interpolate(features, t)
            return self.rate(u, h, tau)

        # 默认每两个相邻输出时刻之间走一步，也可指定更小的内部步长。
        options = {} if self.step == DT else {"step_size": self.step}
        return odeint(dynamics, h0, times, method="rk4", options=options)


class FrequencyPooling(nn.Module):
    """对所有候选同时做相位对齐投影。输入不包含当前试次的目标编号。"""

    def __init__(self, freqs, phases, dropout):
        super().__init__()
        self.register_buffer("freqs", torch.as_tensor(freqs, dtype=torch.float32).reshape(40))
        self.register_buffer("phases", torch.as_tensor(phases, dtype=torch.float32).reshape(40))
        # 每个候选均使用同一组权重，输入为 3 次谐波 × 32 维 × 3 个分量。
        self.score = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * 32 * 3, 1, bias=False))

    def forward(self, h):
        # 首个池化点在刺激开始后 2 ms，时间单位为秒。
        t = torch.arange(len(h), device=h.device, dtype=h.dtype) * DT + DT / 4
        harmonics = h.new_tensor([1, 2, 3])
        angle = 2 * math.pi * self.freqs[:, None] * t + self.phases[:, None]
        angle = angle[:, None, :] * harmonics[None, :, None]
        basis = torch.stack((angle.cos(), angle.sin()), dim=2)
        centered = h - h.mean(dim=0, keepdim=True)
        proj = torch.einsum("fkst,tbd->bfksd", basis, centered) * (2 / len(h))
        magnitude = torch.linalg.vector_norm(proj, dim=3, keepdim=True)
        # 在同一试次的 40 个候选间归一化，保留候选之间的幅度差异。
        values = torch.cat((proj, magnitude), dim=3).flatten(2)
        scale = (values.square().mean(dim=1, keepdim=True) + 1e-8).sqrt()
        return self.score(values / scale).squeeze(-1)


class CNNGRUODE(nn.Module):
    """端到端分类器，返回 40 类 logits 和完整隐状态轨迹。"""

    def __init__(self, step=DT, tau=0.04, multiscale=False, dropout=0.0,
                 learn_tau=False, references=None):
        super().__init__()
        self.encoder = MultiScaleCNNEncoder() if multiscale else CNNEncoder()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(64, 40)
        self.gru_ode = GRUODE(step, tau, learn_tau)
        self.frequency_pool = FrequencyPooling(*references, dropout) if references is not None else None

    def forward(self, eeg):
        features = self.encoder(eeg)
        trajectory = self.gru_ode(features)

        mean_pool = trajectory.mean(dim=0)
        max_pool = trajectory.amax(dim=0)
        pooled = torch.cat((mean_pool, max_pool), dim=-1)
        logits = self.head(self.dropout(pooled))
        if self.frequency_pool is not None:
            # 两个线性得分相加，等价于拼接后采用分块线性分类头。
            logits = logits + self.frequency_pool(trajectory)
        return logits, trajectory

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """兼容拆分前保存在模型顶层的门控层和候选层权重。"""
        if "gates.weight" in state_dict:
            state_dict = {
                "gru_ode." + key if key.startswith(("gates.", "candidate.")) else key: value
                for key, value in state_dict.items()
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
