"""Analysis of the within-domain reweighting experiment (PREREGISTRATION_9.md).

Each reweighted recipe B (flat: T = 2; conc: T = 2/3) is compared with natural sampling A (T = 1). All losses are on
the natural held-out set; each is the mean over three seeds.

Primary statistic s_B: the OLS slope of ln k on ln D, where k(D) = D_A*(L_B(D)) / D. Here D_A* is the natural-sampling
data size with the same loss, found by linear interpolation of ln D against A's mean loss. Points whose loss lies
outside A's range are dropped, and at least three must remain. With power laws and a common floor,
s_B = beta_B / beta_A - 1, so the quanta model predicts s > 0 for flat and s < 0 for conc; universality predicts
s = 0.

Null (no change of exponent): B's mean curve is A's mean curve shifted by a constant in ln D, fitted by least squares.
Seeds are simulated around both curves with the pooled seed SD, 5,000 replicates. p is one-sided in the predicted
direction, with Holm's correction over the two contrasts.

Interval: the 95% percentile interval of s from a parametric bootstrap around the observed mean curves.

Usage: python analysis9.py <runs_dir> <out.json>
"""
import glob
import json
import os
import sys

import numpy as np

TEMPS, SEEDS, B_REPS = ["conc", "natural", "flat"], [0, 1, 2], 5000      # T = 2/3, 1, 2
PRED = {"flat": +1, "conc": -1}


def load(runs):
    L, bins, Ds = {}, {}, None
    for T in TEMPS:
        for s in SEEDS:
            r = json.load(open(os.path.join(runs, f"run_{T}_s{s}.json")))
            tok = [p["tokens"] for p in r["points"]]                  # tokens actually seen at each point
            Ds = tok if Ds is None else Ds
            assert tok == Ds and len(r["points"]) == len(r["Ds"]), (T, s)
            L[(T, s)] = np.array([p["loss"] for p in r["points"]])
            bins[(T, s)] = np.array([p["loss_by_cluster_share_bin"] for p in r["points"]])
    return np.log(np.array(Ds, float)), L, bins


def slope(lnD, LA, LB):
    """Exchange-rate slope of B against A (both mean curves over the same lnD)."""
    lo, hi = LA.min(), LA.max()
    ok = (LB >= lo) & (LB <= hi)
    if ok.sum() < 3:
        return np.nan, int(ok.sum())
    lnA = np.interp(-LB[ok], -LA, lnD)           # A is decreasing in lnD
    y = lnA - lnD[ok]
    return float(np.polyfit(lnD[ok], y, 1)[0]), int(ok.sum())


def interp_extrap(x, xp, fp):
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (fp[1] - fp[0]) / (xp[1] - xp[0]) * (x[lo] - xp[0])
    y[hi] = fp[-1] + (fp[-1] - fp[-2]) / (xp[-1] - xp[-2]) * (x[hi] - xp[-1])
    return y


def null_shift(lnD, LA, LB):
    cs = np.linspace(-3, 3, 6001)
    err = [np.sum((interp_extrap(lnD + c, lnD, LA) - LB) ** 2) for c in cs]
    return float(cs[int(np.argmin(err))])


def test(lnD, LA_seeds, LB_seeds, sigma, sign, rng, reps=B_REPS):
    LA, LB = LA_seeds.mean(0), LB_seeds.mean(0)
    s_obs, n_ok = slope(lnD, LA, LB)
    c = null_shift(lnD, LA, LB)
    LB0 = interp_extrap(lnD + c, lnD, LA)
    n = LA_seeds.shape[0]
    null, boot = [], []
    for _ in range(reps):
        a = LA + rng.standard_normal(len(lnD)) * sigma / np.sqrt(n)
        b0 = LB0 + rng.standard_normal(len(lnD)) * sigma / np.sqrt(n)
        b1 = LB + rng.standard_normal(len(lnD)) * sigma / np.sqrt(n)
        a1 = LA + rng.standard_normal(len(lnD)) * sigma / np.sqrt(n)
        null.append(slope(lnD, a, b0)[0])
        boot.append(slope(lnD, a1, b1)[0])
    null, boot = np.array(null), np.array(boot)
    null, boot = null[np.isfinite(null)], boot[np.isfinite(boot)]
    p = float((1 + np.sum(sign * null >= sign * s_obs)) / (1 + len(null))) if np.isfinite(s_obs) else np.nan
    return {"s": s_obs, "points_used": n_ok, "null_shift_lnD": c, "p_one_sided": p,
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if len(boot) else None,
            "null_q": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))]}


def pooled_sigma(L, nD):
    res, dof = 0.0, 0
    for T in TEMPS:
        X = np.stack([L[(T, s)] for s in SEEDS])
        res += float(np.sum((X - X.mean(0)) ** 2))
        dof += (X.shape[0] - 1) * nD
    return float(np.sqrt(res / dof))


def fit_common_floor(lnD, curves):
    """Descriptive: L_T(D) = E + a_T D^-beta_T with one E for all recipes (least squares on the mean curves)."""
    from scipy.optimize import least_squares
    Ts = list(curves)
    Lmin = min(curves[T].min() for T in Ts)

    def res(p):
        E = p[0]
        out = []
        for i, T in enumerate(Ts):
            la, b = p[1 + 2 * i], p[2 + 2 * i]
            out.append(E + np.exp(la - b * lnD) - curves[T])
        return np.concatenate(out)

    p0 = [0.8 * Lmin] + sum([[np.log(curves[T][0] - 0.8 * Lmin) + 0.3 * lnD[0], 0.3] for T in Ts], [])
    lo = [0.0] + [-50, 0.0] * len(Ts)
    hi = [Lmin - 1e-6] + [50, 3.0] * len(Ts)
    r = least_squares(res, p0, bounds=(lo, hi))
    return {"E": float(r.x[0]), "beta": {str(T): float(r.x[2 + 2 * i]) for i, T in enumerate(Ts)}}


if __name__ == "__main__":
    runs, out = sys.argv[1], sys.argv[2]
    lnD, L, bins = load(runs)
    sigma = pooled_sigma(L, len(lnD))
    rng = np.random.default_rng(9)
    A = np.stack([L[("natural", s)] for s in SEEDS])
    R = {"Ds": np.exp(lnD).round().tolist(), "pooled_seed_sd": sigma,
         "mean_loss": {str(T): np.stack([L[(T, s)] for s in SEEDS]).mean(0).tolist() for T in TEMPS},
         "seed_sd": {str(T): np.stack([L[(T, s)] for s in SEEDS]).std(0, ddof=1).tolist() for T in TEMPS},
         "contrasts": {}}
    for T in ["flat", "conc"]:
        Bm = np.stack([L[(T, s)] for s in SEEDS])
        R["contrasts"][str(T)] = test(lnD, A, Bm, sigma, PRED[T], rng)
    ps = {T: R["contrasts"][str(T)]["p_one_sided"] for T in ["flat", "conc"]}
    order = sorted(ps, key=ps.get)
    run_max = 0.0
    for i, T in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - i) * ps[T]))
        R["contrasts"][str(T)]["p_holm"] = run_max
        R["contrasts"][str(T)]["supported"] = bool(run_max < 0.05)
    # secondary: slopes per bin of cluster share (descriptive), and common-floor fits
    R["by_cluster_share_bin"] = {}
    for T in ["flat", "conc"]:
        R["by_cluster_share_bin"][str(T)] = []
        for k in range(5):
            a = np.stack([bins[("natural", s)][:, k] for s in SEEDS]).mean(0)
            b = np.stack([bins[(T, s)][:, k] for s in SEEDS]).mean(0)
            R["by_cluster_share_bin"][str(T)].append({"bin": k, "slope": slope(lnD, a, b)[0],
                                                      "loss_diff_vs_natural": (b - a).tolist()})
    R["common_floor_fit"] = fit_common_floor(lnD, {T: np.stack([L[(T, s)] for s in SEEDS]).mean(0) for T in TEMPS})
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps({"sigma": sigma, "contrasts": R["contrasts"], "common_floor_fit": R["common_floor_fit"]}, indent=1))
