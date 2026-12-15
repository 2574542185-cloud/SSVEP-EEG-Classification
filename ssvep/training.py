import time
from .plots import write as save
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from . import data as b
import math


def learning_rate(args, epoch):
    """预热到峰值，随后余弦衰减至峰值的 1%。"""
    warmup = min(args.warmup, args.epochs)
    if epoch <= warmup:
        return args.lr * epoch / warmup
    if not args.cosine:
        return args.lr
    start = max(1, warmup)
    progress = (epoch - start) / max(1, args.epochs - start)
    return args.lr * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def fit(folder, sets, stats, seed, args, checkpoint, model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    (x,y),(vx,vy),_ = sets
    history = []
    best = (-1,-np.inf)
    # A run may stop before the end of its original cosine schedule.
    limit = min(args.epochs, getattr(args, 'stop_after', args.epochs))
    for epoch in range(1, limit+1):
        lr = learning_rate(args, epoch)
        optimizer.param_groups[0]['lr'] = lr
        model.train()
        total = correct = 0
        for idx in torch.randperm(len(x),device=x.device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits,h = model(x[idx])
            loss = cross_entropy(logits,y[idx])
            if not loss.isfinite() or not h.isfinite().all():
                raise FloatingPointError(folder)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()*len(idx)
            correct += (logits.argmax(1)==y[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(batch)[0] for batch in vx.split(256)])
            val_loss = cross_entropy(logits,vy).item()
            val_acc = (logits.argmax(1)==vy).sum().item()/len(vy)
        assert np.isfinite(val_loss)
        tau = torch.as_tensor(model.gru_ode.tau).detach()
        history.append(dict(epoch=epoch, lr=lr, tau_min=tau.min().item(), tau_max=tau.max().item(),
                            loss=total/len(x),acc=correct/len(y),
                            val_loss=val_loss,val_acc=val_acc))
        save(folder/'history.csv',history)
        print(f'{folder.name} epoch {epoch} val_acc={val_acc:.2%} loss={val_loss:.4f}',flush=True)
        if (val_acc,-val_loss)>best:
            best, best_epoch = (val_acc,-val_loss),epoch
            torch.save(dict(weights=model.state_dict(),stats=stats,epoch=epoch,
                            kind='gruode',step=args.step,tau=args.tau,seed=seed,
                            subjects=args.subjects,bandpass=args.bandpass,
                            multiscale=args.multiscale,dropout=args.dropout,
                            frequency_pool=args.frequency_pool, learn_tau=args.learn_tau,
                            warmup=args.warmup, cosine=args.cosine,
                            lr=args.lr,batch_size=args.batch_size,weight_decay=args.weight_decay,
                            patience=args.patience,epochs=args.epochs,
                            seconds=x.shape[-1]/250,channels=b.CHANNELS),checkpoint)
        if epoch-best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(checkpoint,map_location=args.device,weights_only=True)['weights'])
    return model,best_epoch


def metrics(y, p, seconds):
    matrix = np.zeros((40, 40), int)
    np.add.at(matrix, (y, p), 1)
    a = matrix.trace()/len(y)
    f1 = (2*matrix.diagonal()/(matrix.sum(1)+matrix.sum(0))).mean()
    bits = 0 if a <= .025 else np.log2(40)+a*np.log2(a)
    if .025 < a < 1:
        bits += (1-a)*np.log2((1-a)/39)
    return a, f1, bits*60/seconds


@torch.inference_mode()
def test(folder, seconds, seed, test_set, model, epoch, args):
    x, labels = test_set
    model.eval()
    model(x[:1])[0].argmax().item()
    # Measure single-trial latency separately from batched evaluation.
    times = []
    for sample in x[::80]:
        start = time.perf_counter()
        model(sample[None])[0].argmax().item()
        times.append((time.perf_counter()-start)*1000)
    rows = []
    trajectory = np.lib.format.open_memmap(
        folder/'trajectory.npy', mode='w+', dtype='float32',
        shape=(x.size(-1)//2, len(x), 32))
    for batch in x.split(128):
        logits, h = model(batch)
        start = len(rows)
        trajectory[:, start:start+len(batch)] = h.cpu().numpy()
        for i, pred in enumerate(logits.argmax(1).tolist(), start):
            rows.append(dict(subject=args.subjects[i//80], block=5+(i%80)//40,
                             target=labels[i].item()+1, prediction=pred+1))
    trajectory.flush()
    del trajectory
    save(folder/'predictions.csv', rows)
    y = labels.cpu().numpy()
    p = np.array([r['prediction']-1 for r in rows])
    a, f, itr = metrics(y, p, seconds)
    per_subject = []
    for i, subject in enumerate(args.subjects):
        span = slice(i*80, (i+1)*80)
        acc, f1, rate = metrics(y[span], p[span], seconds)
        per_subject.append(dict(subject=subject, accuracy=acc, macro_f1=f1, itr=rate, ms=times[i]))
    save(folder/'subjects.csv', per_subject)
    result = dict(model='CNN+GRU-ODE', seconds=seconds, seed=seed, accuracy=a,
                  macro_f1=f, itr=itr, ms=np.mean(times), epoch=epoch,
                  params=sum(p.numel() for p in model.parameters()), device=str(x.device))
    print(result, flush=True)
    save(folder/'metrics.csv', [result])
