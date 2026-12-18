"""Independent reconstruction of report sections IV, VII and VIII. No archived variant weights."""
import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from ssvep import data
from ssvep.model import CNNGRUODE, MultiScaleCNNEncoder, DT
from ssvep.training import metrics, learning_rate
from ssvep.plots import write

COUNTS = {"full": 34100, "no_fp": 33812, "linear": 9480, "dual": 26940}


class LinearEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(9, 32)

    def forward(self, x):
        frames = self.project(x.transpose(1, 2))
        return frames.reshape(len(x), -1, 2, 32).mean(2).transpose(0, 1)


class Dual(nn.Module):
    """Report equations. The gate width, activation and normalization are reconstruction choices."""
    def __init__(self, freqs, phases):
        super().__init__()
        self.encoder = MultiScaleCNNEncoder()
        self.drive = nn.Linear(32, 12, bias=False)
        self.gate = nn.Linear(32, 12)
        harmonics = torch.arange(1, 4).view(1, 3, 1)
        for name, values in (("omega", 2 * np.pi * freqs), ("phase", phases)):
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.float32).view(40, 1, 1) * harmonics)
        init = torch.tensor([.25, .60, 1., 1.60])
        self.tau_logits = nn.Parameter(torch.logit((init - .05) / 1.9).repeat(40, 3, 1))
        self.alpha = nn.Parameter(torch.zeros(3, 4))
        self.beta = nn.Parameter(torch.tensor(.25))
        self.weights = nn.Sequential(nn.Linear(36, 16), nn.ELU(), nn.Linear(16, 3), nn.Softmax(-1))
        self.dropout = nn.Dropout(.15)
        self.freq_head = nn.Linear(36, 1, bias=False)
        self.time_head = nn.Linear(48, 1, bias=False)

    @staticmethod
    def norm(x):
        return x / (x.square().mean(1, keepdim=True) + 1e-8).sqrt()

    def forward(self, x):
        frames = self.encoder(x)
        u = (self.drive(frames) * self.gate(frames).sigmoid()).reshape(len(frames), -1, 1, 3, 4)
        rho = torch.exp(-DT / (.05 + 1.9 * self.tau_logits.sigmoid()))
        rotation = rho * torch.exp(1j * DT * self.omega)
        t = torch.arange(len(u), device=x.device)[:, None, None, None] * DT + DT / 4
        align = torch.exp(-1j * (self.omega * t + self.phase))
        z = 0
        states = []
        for frame in u.unbind():
            z = rotation * z + (1 - rho) * frame
            states.append(z)
        z = torch.stack(states)
        aligned = z * align[:, None]
        q = torch.lerp(aligned.mean(0), aligned[-1], self.alpha.sigmoid().to(z.dtype))
        spec = self.norm(torch.cat([q.real, q.imag, q.abs()], -1).flatten(2))
        weighted = spec.unflatten(-1, (3, 12)) * self.weights(spec).unsqueeze(-1)
        temporal = torch.cat([z.real.mean(0), z.imag.mean(0), z.real.amax(0), z.imag.amax(0)], -1)
        sf = self.freq_head(self.dropout(weighted.flatten(2)))
        st = self.time_head(self.dropout(self.norm(temporal.flatten(2))))
        return (sf + self.beta * st).squeeze(-1), frames


def make(name, freqs, phases):
    if name == "dual":
        model = Dual(freqs, phases)
    else:
        refs = None if name == "no_fp" else (freqs, phases)
        model = CNNGRUODE(multiscale=True, learn_tau=True, dropout=.15, references=refs)
        if name == "linear":
            model.encoder = LinearEncoder()
    n = sum(p.numel() for p in model.parameters())
    if n != COUNTS[name]:
        raise ValueError((name, n))
    print(name, n, "parameters")
    return model


def check():
    for name in COUNTS:
        model = make(name, np.linspace(8., 15.8, 40), np.zeros(40))
        logits = model(torch.randn(2, 9, 500))[0]
        nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        if logits.shape != (2, 40) or not all(p.grad is not None and p.grad.isfinite().all()
                                              for p in model.parameters()):
            raise RuntimeError(name)
        print("PASS synthetic forward/backward", name)


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch)[0] for batch in x.split(64)])


def run(args):
    sets, stats = data.split(2, args.device, args.subjects, True)
    (x, y), (vx, vy), (tx, ty) = sets
    out = Path("runs") / (args.variant + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    print("Output:", out)
    model = make(args.variant, data.freqs, data.phases).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    best, history = (-1, -float("inf")), []
    for epoch in range(1, args.stop_after + 1):
        start = perf_counter()
        lr = learning_rate(args, epoch)
        optimizer.param_groups[0]["lr"] = lr
        model.train()
        correct = 0
        for ids in torch.randperm(len(x), device=x.device).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])[0]
            loss = nn.functional.cross_entropy(logits, y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            correct += (logits.argmax(1) == y[ids]).sum().item()
        val = predict(model, vx)
        score = ((val.argmax(1) == vy).sum().item(), -nn.functional.cross_entropy(val, vy).item())
        history.append(dict(epoch=epoch, lr=lr, acc=correct/len(x), val_acc=score[0]/len(vx),
                            val_loss=-score[1], seconds=perf_counter()-start))
        print(history[-1])
        write(out/"history.csv", history)
        if score > best:
            best, selected = score, epoch
            torch.save(dict(weights=model.state_dict(), epoch=epoch, stats=stats,
                            config=vars(args)), out/"best.pth")
        if epoch - selected >= 25:
            break
    model.load_state_dict(torch.load(out/"best.pth", weights_only=True, map_location=args.device)["weights"])
    with torch.inference_mode():
        model.eval()
        model(tx[:1])[0].argmax().item()
        times = []
        for sample in tx[::80]:
            start = perf_counter()
            model(sample[None])[0].argmax().item()
            times.append(1000 * (perf_counter()-start))
    p = predict(model, tx).argmax(1).cpu().numpy()
    y = ty.cpu().numpy()
    acc, f1, _ = metrics(y, p, 2)
    result = dict(model=args.variant, epoch=selected, correct=int((p == y).sum()), n=len(y),
                  accuracy=acc, macro_f1=f1, ms=np.mean(times), params=COUNTS[args.variant])
    print(result)
    write(out/"metrics.csv", [result])
    write(out/"predictions.csv", [dict(subject=args.subjects[i//80], block=5+i%80//40,
                                       target=y[i]+1, prediction=v+1) for i,v in enumerate(p)])
    write(out/"latency.csv", [dict(subject=s, ms=t) for s,t in zip(args.subjects,times)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["check", *COUNTS])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(1, 36), default=list(range(1, 36)))
    parser.add_argument("--stop-after", type=int, default=50)
    parser.set_defaults(epochs=200, lr=.001, cosine=True, warmup=5, seed=42)
    args = parser.parse_args()
    if not 1 <= args.stop_after <= 50:
        parser.error("--stop-after must be in 1..50")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.variant == "check":
        check()
    else:
        run(args)
