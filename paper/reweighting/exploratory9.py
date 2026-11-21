"""Exploratory diagnostics for analysis 9. NOT pre-registered; written after results9.json was committed.

Questions:
  1. Is the natural curve a power law over 5-160M tokens? (change in loss per doubling of D)
  2. Where does the seed variance come from? (seed SD per recipe and size)
  3. The exchange rate k(D) at each point, using the pre-registered interpolation.
  4. Seed-paired differences at the largest size (each seed shares its initialization across recipes).
  5. Split of each recipe's effect into a global part (the effect on the main loss, which is the token-weighted mean
     of the five cluster-share bins) and a tilt (rarest bin minus most frequent bin), per size and per seed.
  6. Per-bin curves: the natural loss in each bin, its change per doubling of D, and the exchange rate of each recipe
     within each bin (same interpolation as the primary analysis, applied to the bin's mean curves).
  7. Composition of the first 5-40M tokens of every stream, rebuilt with the same random generator as
     make_streams.py: total-variation distance to q, and the token share of the clusters that the recipe upweights.

Usage: python exploratory9.py <runs_dir> <prep_dir> <out.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_streams import RECIPES, D_MAX, MARGIN, recipe_shares  # noqa: E402

TEMPS, SEEDS = ["natural", "flat", "conc"], [0, 1, 2]
PREFIXES = [5_000_000, 10_000_000, 20_000_000, 40_000_000]


def load(runs):
    out = {}
    for T in TEMPS:
        for s in SEEDS:
            r = json.load(open(os.path.join(runs, f"run_{T}_s{s}.json")))
            out[(T, s)] = {"loss": np.array([p["loss"] for p in r["points"]]),
                           "bins": np.array([p["loss_by_cluster_share_bin"] for p in r["points"]]),
                           "w": np.array(r["points"][0]["tokens_by_bin"]) / np.sum(r["points"][0]["tokens_by_bin"]),
                           "tokens": [p["tokens"] for p in r["points"]]}
    return out


def exchange_rate(lnD, LA, LB):
    ok = (LB >= LA.min()) & (LB <= LA.max())
    k = np.full(len(lnD), np.nan)
    k[ok] = np.exp(np.interp(-LB[ok], -LA, lnD) - lnD[ok])
    return k


def prefix_composition(prep):
    pool = np.load(os.path.join(prep, "pool_docs.npy"))
    cl = np.load(os.path.join(prep, "pool_cluster.npy"))
    offs = np.load(os.path.join(prep, "offsets.npy"))
    lens = (offs[pool + 1] - offs[pool]) + 1
    C = cl.max() + 1
    avail = np.bincount(cl, weights=lens, minlength=C)
    p = avail / avail.sum()
    res = {}
    for name, T in RECIPES.items():
        q = recipe_shares(p, T)
        need = D_MAX * q * MARGIN
        up = q > p
        for seed in SEEDS:                                       # same generator calls as make_streams.py
            rng = np.random.default_rng([seed, int(round(100 * T))])
            chosen = []
            for c in range(C):
                docs = np.where(cl == c)[0]
                docs = docs[rng.permutation(len(docs))]
                cum = np.cumsum(lens[docs])
                chosen.append(docs[:int(np.searchsorted(cum, need[c])) + 1])
            order = np.concatenate(chosen)
            order = order[rng.permutation(len(order))]
            cum = np.cumsum(lens[order])
            row = {}
            for P in PREFIXES:
                n = int(np.searchsorted(cum, P)) + 1
                comp = np.bincount(cl[order[:n]], weights=lens[order[:n]], minlength=C)
                comp /= comp.sum()
                row[str(P)] = {"tv_to_q": float(0.5 * np.abs(comp - q).sum()),
                               "share_of_upweighted_clusters": float(comp[up].sum()),
                               "expected_share_of_upweighted_clusters": float(q[up].sum()),
                               "mean_article_tokens": float(lens[order[:n]].mean())}
            res[f"{name}_s{seed}"] = row
    return res


if __name__ == "__main__":
    runs, prep, out = sys.argv[1], sys.argv[2], sys.argv[3]
    R = load(runs)
    lnD = np.log(np.array(R[("natural", 0)]["tokens"], float))
    mean = {T: np.stack([R[(T, s)]["loss"] for s in SEEDS]).mean(0) for T in TEMPS}
    E = {"note": "Exploratory; not pre-registered. Written after results9.json was committed.",
         "tokens": R[("natural", 0)]["tokens"]}
    # 1. shape of the natural curve
    E["natural_drop_per_doubling"] = (-np.diff(mean["natural"])).tolist()
    # 2. seed SD per recipe and size
    E["seed_sd"] = {T: np.stack([R[(T, s)]["loss"] for s in SEEDS]).std(0, ddof=1).tolist() for T in TEMPS}
    E["loss_per_seed"] = {f"{T}_s{s}": R[(T, s)]["loss"].tolist() for T in TEMPS for s in SEEDS}
    # 3. exchange rates per point
    E["exchange_rate"] = {T: [None if not np.isfinite(x) else float(x)
                              for x in exchange_rate(lnD, mean["natural"], mean[T])] for T in ["flat", "conc"]}
    # 4. seed-paired differences at the largest size
    E["paired_diff_at_largest"] = {T: [float(R[(T, s)]["loss"][-1] - R[("natural", s)]["loss"][-1]) for s in SEEDS]
                                   for T in ["flat", "conc"]}
    # 5. global part and tilt, per seed and size
    E["global_and_tilt"] = {}
    for T in ["flat", "conc"]:
        g = np.stack([R[(T, s)]["loss"] - R[("natural", s)]["loss"] for s in SEEDS])
        d = np.stack([R[(T, s)]["bins"] - R[("natural", s)]["bins"] for s in SEEDS])   # seed x size x bin
        tilt = d[:, :, 0] - d[:, :, 4]
        E["global_and_tilt"][T] = {"global_mean": g.mean(0).tolist(), "global_sd": g.std(0, ddof=1).tolist(),
                                   "tilt_mean": tilt.mean(0).tolist(), "tilt_sd": tilt.std(0, ddof=1).tolist()}
    # 6. per-bin curves
    mb = {T: np.stack([R[(T, s)]["bins"] for s in SEEDS]).mean(0) for T in TEMPS}         # size x bin
    E["natural_loss_by_bin"] = mb["natural"].tolist()
    E["natural_drop_per_doubling_by_bin"] = (-np.diff(mb["natural"], axis=0)).tolist()
    E["exchange_rate_by_bin"] = {T: [[None if not np.isfinite(x) else float(x)
                                      for x in exchange_rate(lnD, mb["natural"][:, b], mb[T][:, b])] for b in range(5)]
                                 for T in ["flat", "conc"]}
    # 7. composition of stream prefixes
    E["stream_prefixes"] = prefix_composition(prep)
    json.dump(E, open(out, "w"), indent=1)
    np.set_printoptions(precision=4, suppress=True)
    print("drop per doubling (natural):", np.array(E["natural_drop_per_doubling"]))
    for T in TEMPS:
        print(f"seed SD {T:8s}", np.array(E["seed_sd"][T]))
    for T in ["flat", "conc"]:
        print(f"k {T}:", E["exchange_rate"][T])
        print(f"paired diff at 160M {T}:", np.round(E["paired_diff_at_largest"][T], 4))
        gt = E["global_and_tilt"][T]
        print(f"  global {T}:", np.array(gt["global_mean"]), "+-", np.array(gt["global_sd"]))
        print(f"  tilt   {T}:", np.array(gt["tilt_mean"]), "+-", np.array(gt["tilt_sd"]))
    print("natural loss by bin at the largest size:", np.array(E["natural_loss_by_bin"][-1]))
    print("natural drop per doubling by bin (rows: doublings):\n", np.array(E["natural_drop_per_doubling_by_bin"]))
    for T in ["flat", "conc"]:
        print(f"exchange rate by bin {T} (rows: bins rare..frequent):")
        for b in range(5):
            print("  ", [None if x is None else round(x, 3) for x in E["exchange_rate_by_bin"][T][b]])
    for k, row in E["stream_prefixes"].items():
        print(k, " ".join(f"{int(P) // 1_000_000}M: tv {v['tv_to_q']:.3f} up {v['share_of_upweighted_clusters']:.3f}"
                          f"/{v['expected_share_of_upweighted_clusters']:.3f} len {v['mean_article_tokens']:.0f}"
                          for P, v in row.items()))
