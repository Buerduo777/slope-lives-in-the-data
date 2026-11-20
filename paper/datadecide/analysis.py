"""Test of Prediction 6 on DataDecide, implementing PREREGISTRATION.md exactly.

Usage: python analysis.py <ppl.parquet> <out.json> [n_boot]

Data: allenai/DataDecide-ppl-results (HuggingFace), data/train-00000-of-00001.parquet.
"""
import json
import os
import sys

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")      # small problems: one thread per process, parallel bootstrap instead
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

SIZES = {"4M": 4e6, "6M": 6e6, "8M": 8e6, "10M": 10e6, "14M": 14e6, "16M": 16e6, "20M": 20e6,
         "60M": 60e6, "90M": 90e6, "150M": 150e6, "300M": 300e6, "530M": 530e6, "750M": 750e6, "1B": 1e9}
TARGET = "1B"
RIDGE = 1e-3


# ----------------------------------------------------------------------------- data
def load(path):
    df = pd.read_parquet(path)
    sets = [c for c in df.columns if c.startswith("eval/")]
    for c in sets:
        df[c] = np.log(df[c])                      # L = ln(perplexity)
    df["MEAN"] = df[sets].mean(axis=1)             # primary target: mean over the 11 sets
    # complete runs: final step >= 95% of the default seed's final step (same recipe, size)
    fin = df.groupby(["data", "params", "seed"])["step"].max().rename("final").reset_index()
    dft = fin[fin.seed == "default"][["data", "params", "final"]].rename(columns={"final": "def_final"})
    fin = fin.merge(dft, on=["data", "params"])
    fin = fin[fin.final >= 0.95 * fin.def_final]
    df = df.merge(fin[["data", "params", "seed", "final"]], on=["data", "params", "seed"])
    # final loss of a run: mean over checkpoints with step >= 0.9 * final step
    df = df[df.step >= 0.9 * df.final]
    cols = sets + ["MEAN"]
    run = df.groupby(["data", "params", "seed"])[cols].mean().reset_index()
    mean = run.groupby(["data", "params"])[cols].mean()
    std = run.groupby(["data", "params"])[cols].std(ddof=1)
    nseed = run.groupby(["data", "params"]).size()
    recipes = sorted(run["data"].unique())
    return recipes, sets, mean, std, nseed


def matrix(mean, recipes, sizes, col):
    return np.array([[mean.loc[(r, s), col] for s in sizes] for r in recipes])


# ----------------------------------------------------------------------------- exponent fits
def fit_shared_floor(L, N):
    """L[r, k] = E + A_r N_k^-e_r, one shared E, least squares on ln L."""
    R, K = L.shape
    lnN, lnL = np.log(N), np.log(L)
    Emax = L.min() * (1 - 1e-6)

    def resid(p):
        E, la, e = p[0], p[1:R + 1], p[R + 1:]
        pred = E + np.exp(la[:, None] - e[:, None] * lnN[None, :])
        return (np.log(pred) - lnL).ravel()

    best = None
    for frac in [0.0, 0.3, 0.6, 0.8, 0.9, 0.95]:
        E0 = frac * Emax
        la0, e0 = np.zeros(R), np.zeros(R)
        for i in range(R):
            b, a = np.polyfit(lnN, np.log(np.maximum(L[i] - E0, 1e-9)), 1)
            la0[i], e0[i] = a, max(min(-b, 4.9), 1e-3)
        p0 = np.concatenate([[E0], la0, e0])
        lo = np.concatenate([[0.0], np.full(R, -50.0), np.zeros(R)])
        hi = np.concatenate([[Emax], np.full(R, 50.0), np.full(R, 5.0)])
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    return {"E": float(p[0]), "e": p[R + 1:], "logA": p[1:R + 1], "cost": float(best.cost)}


def fit_pure_power(L, N):
    lnN = np.log(N)
    return {"E": 0.0, "e": np.array([-np.polyfit(lnN, np.log(row), 1)[0] for row in L])}


# ----------------------------------------------------------------------------- pairs and test
def pairs(Ld, Lt, St, nt, e, ids):
    """ids: original recipe index of each (possibly duplicated) entry."""
    out = []
    n = len(Ld)
    for i in range(n):
        for j in range(i + 1, n):
            if ids[i] == ids[j]:
                continue
            T, U = (i, j) if Ld[i] > Ld[j] else (j, i)
            gap = Ld[T] - Ld[U]
            de = e[T] - e[U]
            dt = Lt[T] - Lt[U]
            se = np.sqrt(St[T] ** 2 / nt[T] + St[U] ** 2 / nt[U])
            R = 1 if dt < -2 * se else (0 if dt > 2 * se else -1)
            out.append((ids[T], ids[U], gap, de, dt, se, R))
    return out


def logistic(x, y):
    """Ridge-penalized logistic regression on standardized columns of x. Returns slope coefficients."""
    z = (x - x.mean(0)) / x.std(0)
    X = np.column_stack([np.ones(len(z)), z])

    def nll(b):
        t = X @ b
        return np.sum(np.logaddexp(0, t) - y * t) + RIDGE * np.sum(b[1:] ** 2)

    def grad(b):
        t = X @ b
        g = X.T @ (1 / (1 + np.exp(-t)) - y)
        g[1:] += 2 * RIDGE * b[1:]
        return g

    r = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    return r.x[1:]


def analyse(Lfit, Nfit, Ld, Lt, St, nt, ids, fitter):
    f = fitter(Lfit, Nfit)
    P = pairs(Ld, Lt, St, nt, f["e"], ids)
    dec = [p for p in P if p[6] >= 0]
    nrev = sum(p[6] for p in dec)
    res = {"E": f["E"], "n_pairs": len(P), "n_decided": len(dec), "n_reversed": int(nrev),
           "n_preserved": int(len(dec) - nrev), "coef_de": None, "coef_gap": None}
    if nrev >= 1 and len(dec) - nrev >= 1:
        x = np.array([[p[3], p[2]] for p in dec])
        y = np.array([p[6] for p in dec], float)
        b = logistic(x, y)
        res["coef_de"], res["coef_gap"] = float(b[0]), float(b[1])
    rev = [p for p in dec if p[6] == 1]
    pre = [p for p in dec if p[6] == 0]
    res["frac_rev_de_pos"] = float(np.mean([p[3] > 0 for p in rev])) if rev else None
    res["frac_pre_de_pos"] = float(np.mean([p[3] > 0 for p in pre])) if pre else None
    res["single_scale_accuracy"] = float(len(pre) / len(dec)) if dec else None
    return res, f, P


def _boot_one(job):
    return analyse(*job)[0]["coef_de"]


def run_config(mean, std, nseed, recipes, col, fit_sizes, dec_size, fitter, n_boot, seed=0):
    Nfit = np.array([SIZES[s] for s in fit_sizes])
    Lfit = matrix(mean, recipes, fit_sizes, col)
    Ld = np.array([mean.loc[(r, dec_size), col] for r in recipes])
    Lt = np.array([mean.loc[(r, TARGET), col] for r in recipes])
    St = np.array([std.loc[(r, TARGET), col] for r in recipes])
    nt = np.array([nseed.loc[(r, TARGET)] for r in recipes])
    ids = np.arange(len(recipes))
    res, f, P = analyse(Lfit, Nfit, Ld, Lt, St, nt, ids, fitter)
    rng = np.random.default_rng(seed)
    ks = [rng.integers(0, len(recipes), len(recipes)) for _ in range(n_boot)]
    jobs = [(Lfit[k], Nfit, Ld[k], Lt[k], St[k], nt[k], ids[k], fitter) for k in ks]
    if jobs:
        with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
            boots = [b for b in pool.map(_boot_one, jobs, chunksize=4) if b is not None]
    else:
        boots = []
    if boots:
        res["boot_n"] = len(boots)
        res["ci95_de"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    res["exponents"] = {r: float(e) for r, e in zip(recipes, f["e"])}
    res["L_decision"] = {r: float(v) for r, v in zip(recipes, Ld)}
    res["L_target"] = {r: float(v) for r, v in zip(recipes, Lt)}
    res["pairs"] = [{"T": recipes[p[0]], "U": recipes[p[1]], "gap_d": float(p[2]), "delta_e": float(p[3]),
                     "d_t": float(p[4]), "se_t": float(p[5]), "R": int(p[6])} for p in P]
    return res


def verdict(res):
    if res["n_reversed"] < 10 or res.get("ci95_de") is None:
        return "inconclusive"
    lo, hi = res["ci95_de"]
    if res["coef_de"] > 0 and lo > 0:
        return "supported"
    if res["coef_de"] < 0 and hi < 0:
        return "contradicted"
    return "inconclusive"


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    recipes, sets, mean, std, nseed = load(path)
    below150 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M"]
    R = {}
    # primary
    R["primary"] = run_config(mean, std, nseed, recipes, "MEAN", below150, "150M", fit_shared_floor, n_boot)
    R["primary"]["verdict"] = verdict(R["primary"])
    nb2 = max(200, n_boot // 4)
    # S1: pure power law
    R["S1_pure_power"] = run_config(mean, std, nseed, recipes, "MEAN", below150, "150M", fit_pure_power, nb2, 1)
    # S2: each validation set
    R["S2_per_set"] = {}
    for c in sets:
        name = c.split("/")[1].replace("-validation", "")
        R["S2_per_set"][name] = run_config(mean, std, nseed, recipes, c, below150, "150M", fit_shared_floor, nb2, 2)
    # S3: fit including the decision scale
    R["S3_fit_to_150M"] = run_config(mean, std, nseed, recipes, "MEAN", below150 + ["150M"], "150M",
                                     fit_shared_floor, nb2, 3)
    # S4: other decision scales
    R["S4_decision_90M"] = run_config(mean, std, nseed, recipes, "MEAN", below150[:-1], "90M",
                                      fit_shared_floor, nb2, 4)
    R["S4_decision_300M"] = run_config(mean, std, nseed, recipes, "MEAN", below150 + ["150M"], "300M",
                                       fit_shared_floor, nb2, 5)
    for k, v in R.items():
        if k == "S2_per_set":
            for v2 in v.values():
                v2["verdict"] = verdict(v2)
        elif k != "primary":
            v["verdict"] = verdict(v)
    json.dump(R, open(out, "w"), indent=1)

    def line(name, v):
        ci = v.get("ci95_de")
        cis = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "n/a"
        cd = f"{v['coef_de']:+.2f}" if v["coef_de"] is not None else "n/a"
        fr = v["frac_rev_de_pos"]; fp = v["frac_pre_de_pos"]
        print(f"{name:22s} E={v['E']:.3f} decided={v['n_decided']:3d} reversed={v['n_reversed']:3d} "
              f"acc={v['single_scale_accuracy']:.2f} coef_de={cd} CI={cis} "
              f"P(de>0|rev)={fr if fr is None else round(fr, 2)} P(de>0|pres)={fp if fp is None else round(fp, 2)} "
              f"-> {v['verdict']}")
    line("PRIMARY", R["primary"])
    for k in ["S1_pure_power", "S3_fit_to_150M", "S4_decision_90M", "S4_decision_300M"]:
        line(k, R[k])
    for k, v in R["S2_per_set"].items():
        line("S2 " + k, v)
