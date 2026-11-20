"""Multitask sparse parity experiment: does reshaping the *training* skill
distribution change the data-scaling exponent measured on a *fixed* test
distribution?

Setup follows Michaud et al. (2023): T subtasks, each a k-sparse parity over
n_bits random bits; the subtask id is given as a one-hot control prefix.
Test subtask frequencies are Zipf: p_t ∝ t^-(alpha+1).

Training-set conditions (all evaluated on the same test distribution p):
  natural      : task ids i.i.d. from p                     (gamma = alpha)
  flat         : task ids i.i.d. from q ∝ t^-(gamma_flat+1)
  concentrated : task ids i.i.d. from q ∝ t^-(gamma_conc+1)
  capped       : natural pool, at most `cap` examples kept per task, pool size
                 chosen so that the kept set has exactly D examples

Many small MLPs (one per (condition, D, seed)) are trained in parallel with
batched matmuls. Metric: p-weighted test error (and loss) on fresh samples,
best over evaluation checkpoints (early stopping, as in Kaplan et al. 2020).
"""
import argparse
import json
import math
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tasks", type=int, default=128)
ap.add_argument("--n_bits", type=int, default=24)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--gamma_flat", type=float, default=0.1)
ap.add_argument("--gamma_conc", type=float, default=1.0)
ap.add_argument("--cap", type=int, default=600)
ap.add_argument("--conditions", default="natural,flat,concentrated,capped")
ap.add_argument("--Ds", default="3000,6000,12000,25000,50000,100000,200000,400000")
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--width", type=int, default=512)
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--eval_per_task", type=int, default=512)
ap.add_argument("--task_seed", type=int, default=0)
args = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T, NB, K = args.tasks, args.n_bits, args.k
rng = np.random.default_rng(args.task_seed)
subsets = np.stack([rng.choice(NB, K, replace=False) for _ in range(T)])  # [T, K]
subsets_t = torch.tensor(subsets, device=dev)

ranks = np.arange(1, T + 1, dtype=np.float64)


def zipf(e):
    w = ranks ** (-(e + 1.0))
    return w / w.sum()


p_test = zipf(args.alpha)


def labels(task_ids, bits):
    # bits: [..., NB] uint8 in {0,1}; parity of the subset for each task
    sel = subsets_t[task_ids.long()]                     # [..., K]
    b = torch.gather(bits, -1, sel)                       # [..., K]
    return (b.sum(-1) % 2).float()


def capped_counts(D, cap, p):
    """Deterministic expected allocation: natural pool of size S, keep <= cap
    per task; bisection on S so that the kept total equals D."""
    lo, hi = 1.0, 1e12
    for _ in range(200):
        S = math.sqrt(lo * hi)
        kept = np.minimum(S * p, cap).sum()
        if kept < D:
            lo = S
        else:
            hi = S
    c = np.minimum(S * p, cap)
    base = np.floor(c).astype(np.int64)
    rem = D - base.sum()
    frac = c - base
    order = np.argsort(-frac)
    base[order[:rem]] += 1
    return base, S


def make_dataset(cond, D, seed):
    g = np.random.default_rng(10_000 + seed * 7919 + D)
    if cond == "natural":
        ids = g.choice(T, size=D, p=p_test)
        pool = D
    elif cond == "flat":
        ids = g.choice(T, size=D, p=zipf(args.gamma_flat))
        pool = D
    elif cond == "concentrated":
        ids = g.choice(T, size=D, p=zipf(args.gamma_conc))
        pool = D
    elif cond == "capped":
        counts, pool = capped_counts(D, args.cap, p_test)
        ids = np.repeat(np.arange(T), counts)
        g.shuffle(ids)
    else:
        raise ValueError(cond)
    bits = g.integers(0, 2, size=(D, NB), dtype=np.uint8)
    return ids.astype(np.int16), bits, float(pool)


conds = args.conditions.split(",")
Ds = [int(x) for x in args.Ds.split(",")]
runs = [(c, D, s) for c in conds for D in Ds for s in range(args.seeds)]
M = len(runs)
Dmax = max(Ds)
print(f"device={dev} models={M} Dmax={Dmax}", flush=True)

ids_all = torch.zeros(M, Dmax, dtype=torch.int16, device=dev)
bits_all = torch.zeros(M, Dmax, NB, dtype=torch.uint8, device=dev)
Dvec = torch.zeros(M, device=dev)
pools, task_counts = [], []
for m, (c, D, s) in enumerate(runs):
    ids, bits, pool = make_dataset(c, D, s)
    ids_all[m, :D] = torch.from_numpy(ids).to(dev)
    bits_all[m, :D] = torch.from_numpy(bits).to(dev)
    Dvec[m] = D
    pools.append(pool)
    task_counts.append(np.bincount(ids.astype(np.int64), minlength=T).tolist())

d_in = T + NB
H = args.width
torch.manual_seed(1234)
W1 = (torch.randn(M, d_in, H, device=dev) / math.sqrt(d_in)).requires_grad_()
b1 = torch.zeros(M, 1, H, device=dev, requires_grad=True)
W2 = (torch.randn(M, H, 1, device=dev) / math.sqrt(H)).requires_grad_()
b2 = torch.zeros(M, 1, 1, device=dev, requires_grad=True)
params = [W1, b1, W2, b2]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
eye = torch.eye(T, device=dev)


def encode(task_ids, bits):
    return torch.cat([eye[task_ids.long()], bits.float() * 2 - 1], dim=-1)


def forward(x):  # x: [M, B, d_in]
    h = torch.relu(torch.bmm(x, W1) + b1)
    return (torch.bmm(h, W2) + b2).squeeze(-1)


# fixed evaluation set: eval_per_task fresh samples per task (shared across models)
ge = torch.Generator(device="cpu").manual_seed(999)
E = args.eval_per_task
ev_ids = torch.arange(T).repeat_interleave(E).to(dev)
ev_bits = torch.randint(0, 2, (T * E, NB), generator=ge, dtype=torch.uint8).to(dev)
ev_y = labels(ev_ids, ev_bits)
ev_x = encode(ev_ids, ev_bits)
p_t = torch.tensor(p_test, device=dev, dtype=torch.float32)


@torch.no_grad()
def evaluate():
    errs, losses = [], []
    for chunk in torch.split(torch.arange(T * E, device=dev), 16384):
        x = ev_x[chunk].unsqueeze(0).expand(M, -1, -1)
        lg = forward(x)
        y = ev_y[chunk].unsqueeze(0)
        errs.append(((lg > 0).float() != y).float())
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(lg, y.expand_as(lg), reduction="none"))
    err = torch.cat(errs, 1).view(M, T, E).mean(-1)      # [M, T]
    los = torch.cat(losses, 1).view(M, T, E).mean(-1)
    return (err * p_t).sum(-1), (los * p_t).sum(-1), err


best_err = torch.full((M,), 1.0, device=dev)
best_loss = torch.full((M,), 1e9, device=dev)
best_task_err = torch.full((M, T), 0.5, device=dev)
history = []
t0 = time.time()
ar = torch.arange(M, device=dev).unsqueeze(1)
for step in range(1, args.steps + 1):
    idx = (torch.rand(M, args.batch, device=dev) * Dvec.unsqueeze(1)).long()
    ti = ids_all[ar, idx]
    bi = bits_all[ar, idx]
    x = encode(ti, bi)
    y = labels(ti, bi)
    lg = forward(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, y, reduction="none").mean(1).sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    if step % args.eval_every == 0 or step == args.steps:
        e, l, te = evaluate()
        improved = e < best_err
        best_task_err[improved] = te[improved]
        best_err = torch.minimum(best_err, e)
        best_loss = torch.minimum(best_loss, l)
        history.append({"step": step, "err": e.tolist()})
        if step % (args.eval_every * 10) == 0:
            print(f"step {step} {time.time()-t0:.0f}s mean_best_err={best_err.mean().item():.4f}", flush=True)

res = {"args": vars(args), "subsets": subsets.tolist(), "p_test": p_test.tolist(), "runs": []}
for m, (c, D, s) in enumerate(runs):
    res["runs"].append({"cond": c, "D": D, "seed": s, "pool": pools[m],
                        "best_err": best_err[m].item(), "best_loss": best_loss[m].item(),
                        "task_err": best_task_err[m].tolist(), "task_counts": task_counts[m]})
res["history"] = history
res["seconds"] = time.time() - t0
json.dump(res, open(args.out, "w"))
print("saved", args.out, f"{res['seconds']:.0f}s")
