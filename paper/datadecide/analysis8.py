"""Analysis 8 (PREREGISTRATION_8.md): how many directions do data effects have, each with its own size profile?

H8a  Fit CP(m) to the recipe-centered array Y[r, e, s] (25 recipes x 11 sets x 12 sizes), with weights 3/sigma^2_{s,e}.
     m-hat is the smallest m whose weighted RSS lies within a parametric bootstrap from the fitted CP(m) (B = 200;
     refits from 5 starts).
H8b  Per-set true-reversal rates (analysis 2 definition, per-cell SDs) are higher on broad than on narrow sets.
     Exact permutation test over the 330 splits.

Usage: python analysis8.py <ppl.parquet> <out.json> [B]
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis7 as A7  # noqa: E402  (data loader, pooled noise model; single-thread BLAS)
import analysis2 as B2  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

SIZES12 = A7.SIZES12
NARROW = ["dolma_stack", "dolma_pes2o", "m2d2_s2orc", "dolma_reddit", "dolma_books", "dolma_wiki", "wikitext_103"]
BROAD = ["pile", "c4_en", "dolma_common-crawl", "ice"]
STARTS_MAIN, STARTS_BOOT, MAX_RANK = 20, 5, 6


# ----------------------------------------------------------------------------- weighted CP by alternating least squares
def _solve(M, b):
    tr = np.trace(M, axis1=-2, axis2=-1)[..., None, None]
    return np.linalg.solve(M + 1e-12 * tr * np.eye(M.shape[-1]), b[..., None])[..., 0]


def _rss(Y, W, B, A, G):
    return float(np.sum(W[None] * (Y - np.einsum("rd,ed,sd->res", B, A, G)) ** 2))


def _normalize(B, A, G):
    na, ng = np.linalg.norm(A, axis=0), np.linalg.norm(G, axis=0)
    na[na == 0], ng[ng == 0] = 1.0, 1.0
    return B * (na * ng)[None], A / na[None], G / ng[None]


def svd_init(Y, m):
    R, E, K = Y.shape
    def lead(X, k):
        U = np.linalg.svd(X, full_matrices=False)[0]
        out = np.zeros((X.shape[0], k))
        out[:, :min(k, U.shape[1])] = U[:, :k]
        return out
    return (lead(Y.reshape(R, E * K), m), lead(Y.transpose(1, 0, 2).reshape(E, R * K), m),
            lead(Y.transpose(2, 0, 1).reshape(K, R * E), m))


def als(Y, W, init, max_iter=1000, tol=1e-10):
    B, A, G = init
    prev = None
    for _ in range(max_iter):
        # recipe mode: one normal-equation matrix for all recipes
        M = np.einsum("es,ed,sd,ef,sf->df", W, A, G, A, G)
        rhs = np.einsum("res,es,ed,sd->rd", Y, W, A, G)
        B = _solve(np.broadcast_to(M, (B.shape[0],) + M.shape), rhs)
        P = np.einsum("res,rd->esd", Y, B)
        BtB = B.T @ B
        # set mode
        A = _solve(BtB[None] * np.einsum("sd,es,sf->edf", G, W, G), np.einsum("es,sd,esd->ed", W, G, P))
        # size mode
        G = _solve(BtB[None] * np.einsum("ed,es,ef->sdf", A, W, A), np.einsum("es,ed,esd->sd", W, A, P))
        B, A, G = _normalize(B, A, G)
        rss = _rss(Y, W, B, A, G)
        if prev is not None and prev - rss <= tol * prev:
            break
        prev = rss
    return _rss(Y, W, B, A, G), (B, A, G)


def cp_fit(Y, W, m, starts, rng):
    R, E, K = Y.shape
    inits = [svd_init(Y, m)] + [(rng.standard_normal((R, m)), rng.standard_normal((E, m)),
                                  rng.standard_normal((K, m))) for _ in range(starts - 1)]
    best = None
    for init in inits:
        rss, fac = als(Y, W, init)
        if best is None or rss < best[0]:
            best = (rss, fac)
    return best


def center(X):
    return X - X.mean(0, keepdims=True)


def boot_noise(chol, R, rng, n_seeds=3):
    """(R, E, K): per recipe and size, the mean of n_seeds draws from the pooled covariance across sets."""
    K = len(chol)
    E = chol[0].shape[0]
    z = rng.standard_normal((R, K, E))
    return np.einsum("kef,rkf->rek", np.stack(chol), z) / np.sqrt(n_seeds)


# ----------------------------------------------------------------------------- bootstrap workers
_G = {}


def _setup(Yhat, W, chol, m, starts):
    _G.update(Yhat=Yhat, W=W, chol=chol, m=m, starts=starts)


def _boot(seed):
    rng = np.random.default_rng(seed)
    Ys = center(_G["Yhat"] + boot_noise(_G["chol"], _G["Yhat"].shape[0], rng))
    return cp_fit(Ys, _G["W"], _G["m"], _G["starts"], rng)[0]


def rank_test(Y, W, chol, m, B, seed, starts_main=STARTS_MAIN, starts_boot=STARTS_BOOT, pool=None):
    rng = np.random.default_rng(seed)
    rss, fac = cp_fit(Y, W, m, starts_main, rng)
    Yhat = np.einsum("rd,ed,sd->res", *fac)
    seeds = [int(x) for x in rng.integers(0, 2**31 - 1, size=B)]
    if pool is None:
        _setup(Yhat, W, chol, m, starts_boot)
        boots = np.array([_boot(s) for s in seeds])
    else:
        boots = np.array(pool(Yhat, W, chol, m, starts_boot, seeds))
    p = float((1 + np.sum(boots >= rss)) / (1 + B))
    return {"m": m, "rss": rss, "boot_median": float(np.median(boots)), "boot_q95": float(np.quantile(boots, 0.95)),
            "p": p, "B": B}, fac


def select_rank(Y, W, chol, B, seed, max_rank=MAX_RANK, pool=None, starts_main=STARTS_MAIN, starts_boot=STARTS_BOOT):
    tests, facs = [], {}
    for m in range(1, max_rank + 1):
        res, fac = rank_test(Y, W, chol, m, B, seed + m, starts_main, starts_boot, pool)
        tests.append(res)
        facs[m] = fac
        if res["p"] >= 0.05:
            return m, tests, facs
    return max_rank, tests, facs


# ----------------------------------------------------------------------------- data arrays
def arrays(d, sizes):
    R, E = len(d.recipes), len(d.sets)
    L = np.array([[[d.mean.loc[(r, s), c] for s in sizes] for c in d.sets] for r in d.recipes])   # (R, E, K)
    Y = center(L)
    W = np.array([[3.0 / d.sigma[s][e] ** 2 for s in sizes] for e in range(E)])                  # (E, K)
    chol = [d.chol[s] for s in sizes]
    return L, Y, W, chol


def per_set_rates(d, sizes):
    rates = {}
    for e, c in enumerate(d.sets):
        M = np.array([[d.mean.loc[(r, s), c] for s in sizes] for r in d.recipes])
        S = np.array([[d.sd.loc[(r, s), c] for s in sizes] for r in d.recipes])
        n = np.array([[float(d.n.loc[(r, s)]) for s in sizes] for r in d.recipes])
        nab, vab, _ = B2.counts(M, S, n, np.arange(len(d.recipes)))
        rates[d.names[e]] = {"true_reversals": float(vab.sum()), "separated_both": float(nab.sum()),
                             "rate": float(vab.sum() / nab.sum())}
    return rates


def breadth_test(rates):
    names = NARROW + BROAD
    rho = np.array([rates[x]["rate"] for x in names])
    obs = rho[len(NARROW):].mean() - rho[:len(NARROW)].mean()
    perms = []
    for combo in itertools.combinations(range(len(names)), len(BROAD)):
        mask = np.zeros(len(names), bool)
        mask[list(combo)] = True
        perms.append(rho[mask].mean() - rho[~mask].mean())
    perms = np.array(perms)
    return {"delta": float(obs), "p": float(np.mean(perms >= obs - 1e-15)), "n_perms": len(perms),
            "mean_broad": float(rho[len(NARROW):].mean()), "mean_narrow": float(rho[:len(NARROW)].mean())}


def describe(d, fac, sizes, L):
    B, A, G = fac
    m = B.shape[1]
    # signs: size profile positive at 4M, set loadings summing to a positive number
    for k in range(m):
        if G[0, k] < 0:
            G[:, k], B[:, k] = -G[:, k], -B[:, k]
        if A[:, k].sum() < 0:
            A[:, k], B[:, k] = -A[:, k], -B[:, k]
    comps = []
    fam = {r: f for f, rs in A7.FAMILIES.items() if f != "F_Mix" for r in rs}
    for k in range(m):
        comps.append({
            "size_profile": dict(zip(sizes, np.round(G[:, k] / np.abs(G[:, k]).max(), 3).tolist())),
            "decay_1B_over_4M": float(G[-1, k] / G[0, k]) if G[0, k] != 0 else None,
            "set_loadings": dict(zip(d.names, np.round(A[:, k], 3).tolist())),
            "recipe_loadings": {r: round(float(B[i, k]), 4) for i, r in enumerate(d.recipes)},
            "recipe_loadings_by_family": {f: {r: round(float(B[d.recipes.index(r), k]), 4) for r in rs}
                                          for f, rs in A7.FAMILIES.items() if f != "F_Mix"},
            "variance_share": None})
    Yhat = np.einsum("rd,ed,sd->res", B, A, G)
    tot = float(np.sum(center(L) ** 2))
    for k in range(m):
        comps[k]["variance_share"] = float(np.sum(np.einsum("r,e,s->res", B[:, k], A[:, k], G[:, k]) ** 2) / tot)
    return comps, Yhat, fam


def reversals_reproduced(d, Yhat, sizes):
    """Per set: recipe pairs with a true reversal in the data vs in the fitted values (same 2-SE rule, per-cell SDs)."""
    out = {}
    R = len(d.recipes)
    for e, c in enumerate(d.sets):
        M = np.array([[d.mean.loc[(r, s), c] for s in sizes] for r in d.recipes])
        S = np.array([[d.sd.loc[(r, s), c] for s in sizes] for r in d.recipes])
        n = np.array([[float(d.n.loc[(r, s)]) for s in sizes] for r in d.recipes])
        F = Yhat[:, e, :] + M.mean(0, keepdims=True)
        sets = []
        for X in (M, F):
            I, J = np.triu_indices(R, 1)
            gap = X[I] - X[J]
            sig = np.abs(gap) > B2.Z * np.sqrt(S[I] ** 2 / n[I] + S[J] ** 2 / n[J])
            pos, neg = sig & (gap > 0), sig & (gap < 0)
            sets.append({(int(i), int(j)) for i, j, a, b in zip(I, J, pos.any(1), neg.any(1)) if a and b})
        out[d.names[e]] = {"data": len(sets[0]), "fit": len(sets[1]), "both": len(sets[0] & sets[1])}
    return out


def _pool_runner(workers):
    def run(Yhat, W, chol, m, starts, seeds):
        with Pool(workers, initializer=_setup, initargs=(Yhat, W, chol, m, starts)) as p:
            return p.map(_boot, seeds, chunksize=4)
    return run


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    Bn = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    d = A7.Data(path)
    R = {"sets": d.names, "sizes": SIZES12, "recipes": d.recipes, "B": Bn, "narrow": NARROW, "broad": BROAD}
    pool = _pool_runner(min(19, os.cpu_count()))

    L, Y, W, chol = arrays(d, SIZES12)
    mhat, tests, facs = select_rank(Y, W, chol, Bn, seed=8000, pool=pool)
    print("H8a", mhat, tests, flush=True)
    comps, Yhat, _ = describe(d, facs[mhat], SIZES12, L)
    R["H8a"] = {"m_hat": mhat, "tests": tests, "supported": mhat <= 3,
                "n_parameters": mhat * (Y.shape[0] + Y.shape[1] + Y.shape[2]), "n_cells": int(Y.size)}
    R["secondary_i_components"] = comps
    R["secondary_ii_reversals_reproduced"] = reversals_reproduced(d, Yhat, SIZES12)
    json.dump(R, open(out, "w"), indent=1)

    rates = per_set_rates(d, SIZES12)
    R["H8b"] = {"per_set": rates, **breadth_test(rates)}
    R["H8b"]["supported"] = bool(R["H8b"]["delta"] > 0 and R["H8b"]["p"] < 0.05)
    print("H8b", {k: v for k, v in R["H8b"].items() if k != "per_set"}, flush=True)
    json.dump(R, open(out, "w"), indent=1)

    no20 = [s for s in SIZES12 if s != "20M"]
    L2, Y2, W2, chol2 = arrays(d, no20)
    m2, tests2, _ = select_rank(Y2, W2, chol2, Bn, seed=8100, pool=pool)
    R["secondary_iii_without_20M"] = {"m_hat": m2, "tests": tests2}
    print("secondary iii", m2, tests2, flush=True)
    json.dump(R, open(out, "w"), indent=1)
