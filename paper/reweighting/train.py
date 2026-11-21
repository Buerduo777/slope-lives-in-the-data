"""Train one (recipe, seed) of the within-domain reweighting experiment (PREREGISTRATION_9.md).

Warmup-stable-decay schedule with branches. One stable run reads its stream once, in order. For every data size D_i,
the state at 0.8 D_i is copied and trained on the next 0.2 D_i tokens of the same stream with the learning rate
decaying linearly to zero. The branch is then evaluated on the natural held-out set, and the stable run resumes.
Each point therefore corresponds to one pass over the first D_i tokens of the stream, ending in a full decay.

Evaluation: mean token loss on the first EVAL_TOKENS tokens of the held-out articles (natural distribution,
articles separated by end-of-text), in non-overlapping windows of the context length. The loss is also reported in
five bins of held-out tokens, by the natural token share of the article's cluster (quintiles of clusters by share).

Usage: python train.py <prep_dir> <stream_file> <out.json> --seed S [--Ds 5e6,1e7,2e7,4e7,8e7,1.6e8]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import GPT  # noqa: E402

CFG = dict(vocab=8192, d=512, layers=8, heads=8, ctx=512, batch=24, lr=1e-3, warmup=100, wd=0.1,
           betas=(0.9, 0.95), clip=1.0, cooldown=0.2, eval_tokens=4_000_000)


def eval_set(prep, ctx, n_tokens, eot=0):
    tokens = np.memmap(os.path.join(prep, "tokens.u16"), dtype=np.uint16, mode="r")
    offs = np.load(os.path.join(prep, "offsets.npy"))
    hold = np.load(os.path.join(prep, "holdout_docs.npy"))
    hcl = np.load(os.path.join(prep, "holdout_cluster.npy"))
    pcl = np.load(os.path.join(prep, "pool_cluster.npy"))
    pool = np.load(os.path.join(prep, "pool_docs.npy"))
    lens = (offs[pool + 1] - offs[pool]) + 1
    share = np.bincount(pcl, weights=lens, minlength=pcl.max() + 1)
    share /= share.sum()
    order = np.argsort(share)                                   # clusters from smallest to largest share
    cbin = np.empty(len(share), np.int64)
    for b, part in enumerate(np.array_split(order, 5)):
        cbin[part] = b
    seq, bins = [], []
    total = 0
    for d, c in zip(hold, hcl):
        seg = np.append(np.asarray(tokens[offs[d]:offs[d + 1]]), np.uint16(eot))
        seq.append(seg)
        bins.append(np.full(len(seg), cbin[c], np.int8))
        total += len(seg)
        if total >= n_tokens + 1:
            break
    seq, bins = np.concatenate(seq)[:n_tokens + 1], np.concatenate(bins)[:n_tokens + 1]
    n_win = (len(seq) - 1) // ctx
    x = torch.from_numpy(seq[:n_win * ctx].astype(np.int64)).view(n_win, ctx)
    y = torch.from_numpy(seq[1:n_win * ctx + 1].astype(np.int64)).view(n_win, ctx)
    b = torch.from_numpy(bins[1:n_win * ctx + 1].astype(np.int64)).view(n_win, ctx)
    return x, y, b


@torch.no_grad()
def evaluate(model, ev, dev, bs=32):
    x, y, b = ev
    model.eval()
    tot, cnt = torch.zeros(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
    for s in range(0, len(x), bs):
        xb, yb, bb = x[s:s + bs].to(dev), y[s:s + bs].to(dev), b[s:s + bs].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(xb, yb).view(-1).double()
        bb = bb.reshape(-1)
        tot += torch.zeros(5, dtype=torch.float64, device=dev).index_add_(0, bb, loss).cpu()
        cnt += torch.bincount(bb, minlength=5).double().cpu()
    model.train()
    return {"loss": float(tot.sum() / cnt.sum()), "loss_by_cluster_share_bin": (tot / cnt).tolist(),
            "tokens_by_bin": cnt.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prep"), ap.add_argument("stream"), ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--Ds", default="5e6,1e7,2e7,4e7,8e7,1.6e8")
    ap.add_argument("--no_compile", action="store_true")
    a = ap.parse_args()
    cfg = dict(CFG)
    Ds = sorted(int(float(x)) for x in a.Ds.split(","))
    dev = "cuda"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    stream = np.memmap(a.stream, dtype=np.uint16, mode="r")
    tps = cfg["batch"] * cfg["ctx"]
    ends = [D // tps for D in Ds]                                # steps; each point sees ends[i] * tps <= D_i tokens
    starts = [int(round((1 - cfg["cooldown"]) * e)) for e in ends]
    assert (ends[-1] * tps + 1) <= len(stream), "stream too short"
    model = GPT(cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=cfg["betas"], weight_decay=cfg["wd"], fused=True)
    fwd = model if a.no_compile else torch.compile(model)
    ev = eval_set(a.prep, cfg["ctx"], cfg["eval_tokens"])
    res = {"config": cfg, "seed": a.seed, "stream": os.path.basename(a.stream), "Ds": Ds,
           "params_non_embedding": model.n_params(), "params_total": model.n_params(False), "points": []}
    t0 = time.time()

    def batch_at(step):
        s = step * tps
        chunk = torch.from_numpy(stream[s:s + tps + 1].astype(np.int64))
        return chunk[:-1].view(cfg["batch"], cfg["ctx"]).to(dev), chunk[1:].view(cfg["batch"], cfg["ctx"]).to(dev)

    def train_step(step, lr):
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = fwd(x, y).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach()                                    # no host sync per step

    def stable_lr(step):
        return cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"])

    step = 0
    for i, (b, e) in enumerate(zip(starts, ends)):
        while step < b:                                          # stable phase up to the branch point
            train_step(step, stable_lr(step))
            step += 1
        last = i == len(ends) - 1
        snap = None if last else ({k: v.detach().clone() for k, v in model.state_dict().items()},
                                  {"state": {k: {kk: (vv.detach().clone() if torch.is_tensor(vv) else vv)
                                                 for kk, vv in v.items()} for k, v in opt.state_dict()["state"].items()},
                                   "param_groups": opt.state_dict()["param_groups"]})
        br, peak = [], stable_lr(b)
        for s in range(b, e):                                    # decay branch over the next 0.2 D_i tokens
            br.append(train_step(s, peak * (e - s) / (e - b)))
        r = evaluate(model, ev, dev)
        r.update({"D": Ds[i], "tokens": int(e * tps), "steps": e, "train_loss_last_100": float(torch.stack(br[-100:]).float().mean()),
                  "minutes": (time.time() - t0) / 60})
        res["points"].append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                          if k in ("D", "steps", "loss", "train_loss_last_100", "minutes")}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        if snap is not None:
            model.load_state_dict(snap[0])
            opt.load_state_dict(snap[1])
    res["minutes_total"] = (time.time() - t0) / 60
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
