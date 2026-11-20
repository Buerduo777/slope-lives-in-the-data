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
  capped<m>    : expected allocation of a natural pool with at most m examples
                 per task, pool size chosen so that exactly D examples remain
                 ("capped" alone uses --cap)

Many small MLPs (one per (condition, D, seed)) are trained in parallel with
batched matmuls.

Checkpoint selection: two fixed, independently drawn evaluation sets of
eval_per_task fresh inputs per task. The checkpoint is selected on the
VALIDATION set (lowest p-weighted validation error); the reported metric is
the p-weighted TEST error at that checkpoint. For comparison we also record
the test error at the final step and the minimum test error over checkpoints
(selection on the test set, the protocol of the first version).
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
ap.add_argument("--n_bits", type=int, default=16)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--alpha", type=float, default=0.5)
ap.add_argument("--gamma_flat", type=float, default=0.1)
ap.add_argument("--gamma_conc", type=float, default=1.0)
ap.add_argument("--cap", type=int, default=1500, help="cap for the plain 'capped' condition")
ap.add_argument("--conditions", default="natural,flat,concentrated,capped1500,capped4000")
ap.add_argument("--Ds", default="2000,4000,8000,16000,32000,64000,128000")
ap.add_argument("--sweep_caps", default="", help="extra capped runs at --sweep_D only")
ap.add_argument("--sweep_D", type=int, default=128000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--width", type=int, default=512)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-3)
ap.add_argument("--eval_every", type=int, default=1000)
ap.add_argument("--eval_per_task", type=int, default=512)
ap.add_argument("--task_seed", type=int, default=0)
ap.add_argument("--val_seed", type=int, default=998)
ap.add_argument("--test_seed", type=int, default=999)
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


def parse_cond(c):
    if c.startswith("capped"):
        return "capped", (int(c[6:]) if len(c) > 6 else args.cap)
    return c, None


def make_dataset(cond, cap, D, seed):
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
        counts, pool = capped_counts(D, cap, p_test)
        ids = np.repeat(np.arange(T), counts)
        g.shuffle(ids)
    else:
        raise ValueError(cond)
    bits = g.integers(0, 2, size=(D, NB), dtype=np.uint8)
    return ids.astype(np.int16), bits, float(pool)


Ds = [int(x) for x in args.Ds.split(",")]
runs = []   # (name, base_cond, cap, D, seed)
for c in args.conditions.split(","):
    base, cap = parse_cond(c)
    name = f"capped{cap}" if base == "capped" else c
    runs += [(name, base, cap, D, s) for D in Ds for s in range(args.seeds)]
for cap in [int(x) for x in args.sweep_caps.split(",") if x]:
    name = f"capped{cap}"
    for s in range(args.seeds):
        if (name, "capped", cap, args.sweep_D, s) not in runs:
            runs.append((name, "capped", cap, args.sweep_D, s))
M = len(runs)
Dmax = max(r[3] for r in runs)
print(f"device={dev} models={M} Dmax={Dmax}", flush=True)

ids_all = torch.zeros(M, Dmax, dtype=torch.int16, device=dev)
bits_all = torch.zeros(M, Dmax, NB, dtype=torch.uint8, device=dev)
Dvec = torch.zeros(M, device=dev)
pools, task_counts = [], []
for m, (name, base, cap, D, s) in enumerate(runs):
    ids, bits, pool = make_dataset(base, cap, D, s)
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


E = args.eval_per_task


def make_eval_set(seed):
    ge = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.arange(T).repeat_interleave(E).to(dev)
    bits = torch.randint(0, 2, (T * E, NB), generator=ge, dtype=torch.uint8).to(dev)
    return encode(ids, bits), labels(ids, bits)


val_x, val_y = make_eval_set(args.val_seed)
ev_x, ev_y = make_eval_set(args.test_seed)    # seed 999 = the test set of the first version
p_t = torch.tensor(p_test, device=dev, dtype=torch.float32)
CHUNK = max(256, int(2 ** 27 // (M * H)))


@torch.no_grad()
def evaluate(xs, ys):
    errs, losses = [], []
    for chunk in torch.split(torch.arange(T * E, device=dev), CHUNK):
        x = xs[chunk].unsqueeze(0).expand(M, -1, -1)
        lg = forward(x)
        y = ys[chunk].unsqueeze(0)
        errs.append(((lg > 0).float() != y).float())
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(lg, y.expand_as(lg), reduction="none"))
    err = torch.cat(errs, 1).view(M, T, E).mean(-1)      # [M, T]
    los = torch.cat(losses, 1).view(M, T, E).mean(-1)
    return (err * p_t).sum(-1), (los * p_t).sum(-1), err


best_val = torch.full((M,), float("inf"), device=dev)
sel_err = torch.ones(M, device=dev); sel_loss = torch.zeros(M, device=dev)
sel_task = torch.full((M, T), 0.5, device=dev); sel_step = torch.zeros(M, device=dev)
orc_err = torch.ones(M, device=dev); orc_task = torch.full((M, T), 0.5, device=dev)
hist_steps, hist_val, hist_test = [], [], []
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
        ve, _, _ = evaluate(val_x, val_y)
        te, tl, tt = evaluate(ev_x, ev_y)
        imp = ve < best_val                      # strict: earliest checkpoint among ties
        best_val = torch.where(imp, ve, best_val)
        sel_err = torch.where(imp, te, sel_err); sel_loss = torch.where(imp, tl, sel_loss)
        sel_task[imp] = tt[imp]; sel_step[imp] = step
        oi = te < orc_err
        orc_err = torch.where(oi, te, orc_err); orc_task[oi] = tt[oi]
        fin_err, fin_task = te.clone(), tt.clone()
        hist_steps.append(step); hist_val.append(ve.tolist()); hist_test.append(te.tolist())
        if step % (args.eval_every * 10) == 0:
            print(f"step {step} {time.time()-t0:.0f}s mean_sel_err={sel_err.mean().item():.4f}", flush=True)

res = {"args": vars(args), "subsets": subsets.tolist(), "p_test": p_test.tolist(), "runs": []}
for m, (name, base, cap, D, s) in enumerate(runs):
    res["runs"].append({"cond": name, "cap": cap, "D": D, "seed": s, "pool": pools[m],
                        "sel_err": sel_err[m].item(), "sel_loss": sel_loss[m].item(), "sel_step": int(sel_step[m].item()),
                        "sel_task_err": sel_task[m].tolist(),
                        "final_err": fin_err[m].item(), "final_task_err": fin_task[m].tolist(),
                        "oracle_err": orc_err[m].item(), "oracle_task_err": orc_task[m].tolist(),
                        "task_counts": task_counts[m]})
res["history"] = {"steps": hist_steps, "val": hist_val, "test": hist_test}
res["seconds"] = time.time() - t0
json.dump(res, open(args.out, "w"))
print("saved", args.out, f"{res['seconds']:.0f}s")
