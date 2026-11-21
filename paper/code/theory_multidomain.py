"""Exact checks of the several-domain results (theory note paper/theory/geometry.md, part 2).

Two domains of skills, each Zipf with its own exponent:
- fast: alpha = 1.0, data exponent beta = 0.5 (a short tail: it saturates fast);
- slow: alpha = 0.3, beta = 0.23 (a long tail).
Each domain has K_d = 5*10^5 explicit skills, and tau = 100.

A recipe is a pair of domain weights (w_fast, w_slow) with natural sampling inside each domain. Every domain keeps the
same exponent under every recipe, so recipes differ only in composition. A target (evaluation set) is a pair of domain
weights (pi_fast, pi_slow). With D i.i.d. draws, the count of skill (d, k) is Binomial(D, w_d q_dk), so all losses
are exact expectations.

Checks
  G6  On a one-domain target, recipes never change order, at any budget (exact: the binomial tail is monotone in the
      success probability). On a mixed target, two recipes change order at most once (m - 1 = 1) once the budget
      is past the first few head skills (D >= 10^4 here). Below that, discreteness can add sign changes.
  G7  The recipe with more weight on the fast domain wins small and loses big. The budget at which it falls behind
      depends on the target's mix and moves by orders of magnitude between targets (reversals are set-specific).
  G8  Effective exponents differ between recipes at finite budgets and converge to the slow domain's exponent.
      Over a window of 2.4 decades, the departure of the recipes from one shared shape has the "exponent signature"
      used in the paper's exploratory analysis, although no exponent differs inside any domain.
  G9  The optimal weight on the fast domain falls as the budget grows (exact grid search against the mean-count
      first-order condition).

Usage: python theory_multidomain.py <out.json>
"""
import json
import sys

import numpy as np
from scipy.special import zeta
from scipy.stats import binom

TAU, KD = 100, 500_000
kd = np.arange(1, KD + 1, dtype=np.float64)
ALPHA = {"fast": 1.0, "slow": 0.3}
BETA = {d: a / (1 + a) for d, a in ALPHA.items()}
P = {d: kd ** (-(1 + a)) / zeta(1 + a) for d, a in ALPHA.items()}
BEYOND = {d: 1.0 - P[d].sum() for d in ALPHA}
C = {d: (TAU * zeta(1 + a)) ** BETA[d] / (a * zeta(1 + a)) for d, a in ALPHA.items()}   # MC: c_d (w D)^-beta_d


def dom_loss(D, w, d):
    return float(P[d] @ binom.cdf(TAU - 1, int(round(D)), w * P[d]) + BEYOND[d])


def curves(wfs, Ds):
    return {wf: {"fast": np.array([dom_loss(D, wf, "fast") for D in Ds]),
                 "slow": np.array([dom_loss(D, 1 - wf, "slow") for D in Ds])} for wf in wfs}


def target(cv, wf, pif):
    return pif * cv[wf]["fast"] + (1 - pif) * cv[wf]["slow"]


def mc_crossing(wa, wb, pif):
    """Mean-count budget at which recipes with fast weights wa < wb change order on target pif."""
    df = C["fast"] * (wb ** -BETA["fast"] - wa ** -BETA["fast"])                 # < 0: b ahead in the fast domain
    ds = C["slow"] * ((1 - wb) ** -BETA["slow"] - (1 - wa) ** -BETA["slow"])     # > 0: b behind in the slow domain
    ratio = -(pif * df) / ((1 - pif) * ds)
    return float(ratio ** (1.0 / (BETA["fast"] - BETA["slow"])))


def sign_changes(x, tol=1e-12):
    s = np.sign(x[np.abs(x) > tol])
    return int(np.sum(s[1:] != s[:-1]))


def crossing(Ds, diff):
    idx = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    if not len(idx):
        return None
    i = idx[0]
    x0, x1 = np.log(Ds[i]), np.log(Ds[i + 1])
    return float(np.exp(x0 - diff[i] * (x1 - x0) / (diff[i + 1] - diff[i])))


def check_G6_G7():
    wfs = [0.2, 0.35, 0.5, 0.65, 0.8]
    Ds = np.logspace(2.5, np.log10(3e9), 70)
    cv = curves(wfs, Ds)
    out = {}
    for pif in [1.0, 0.95, 0.9, 0.8, 0.0]:
        rows = {}
        for i, a in enumerate(wfs):
            for b in wfs[i + 1:]:
                diff = target(cv, b, pif) - target(cv, a, pif)        # < 0: b (more fast weight) ahead
                reg = Ds >= 1e4                                         # past the first few head skills
                rec = {"sign_changes_all": sign_changes(diff), "sign_changes_D>=1e4": sign_changes(diff[reg]),
                       "b_ahead_at_1e4": bool(diff[reg][0] < 0), "b_ahead_at_largest": bool(diff[-1] < 0)}
                if 0 < pif < 1:
                    rec["crossing_exact_D>=1e4"] = crossing(Ds[reg], diff[reg])
                    rec["crossing_mean_count"] = mc_crossing(a, b, pif)
                rows[f"{a}->{b}"] = rec
        out[str(pif)] = rows
    flat = [r for t in out.values() for r in t.values()]
    both = [r for r in flat if r.get("crossing_exact_D>=1e4")]
    out["summary"] = {
        "max_sign_changes_D>=1e4": max(r["sign_changes_D>=1e4"] for r in flat),
        "max_sign_changes_all_budgets": max(r["sign_changes_all"] for r in flat),
        "one_domain_targets_sign_changes": max(r["sign_changes_all"] for t in ["1.0", "0.0"] for r in out[t].values()),
        "pairs_with_crossing_D>=1e4": len(both),
        "max_rel_err_crossing_vs_mean_count": max(abs(r["crossing_exact_D>=1e4"] / r["crossing_mean_count"] - 1)
                                                 for r in both),
        "crossings_all_wins_small_loses_big": all(r["b_ahead_at_1e4"] and not r["b_ahead_at_largest"] for r in both),
    }
    return out


def check_G8():
    wfs = [0.2, 0.35, 0.5, 0.65, 0.8]
    pif = 0.9
    Dl = np.logspace(3, 9.4, 33)
    cv = curves(wfs, Dl)
    local = {}
    for wf in wfs:
        L = target(cv, wf, pif)
        sl = -np.diff(np.log(L)) / np.diff(np.log(Dl))
        local[str(wf)] = {f"{Dl[i]:.0e}": float(sl[i]) for i in [6, 12, 18, 24, 31]}
    # departure from one shared shape over 12 sizes spanning 2.4 decades
    Dw = np.logspace(5, 7.4, 12)
    cw = curves(wfs, Dw)
    M = np.array([target(cw, wf, pif) for wf in wfs])
    Mc = M - M.mean(1, keepdims=True)
    U, s, Vt = np.linalg.svd(Mc, full_matrices=False)
    departure = Vt[1] * s[1]
    lnD = np.log(Dw)
    Lbar = M.mean(0)
    h = Lbar * (lnD - lnD.mean())
    X = np.column_stack([np.ones_like(Lbar), Lbar])
    h = h - X @ np.linalg.lstsq(X, h, rcond=None)[0]
    corr = float(abs(np.corrcoef(departure, h)[0, 1]))
    return {"target_pi_fast": pif, "beta_fast": BETA["fast"], "beta_slow": BETA["slow"],
            "local_exponents": local, "window": [float(Dw[0]), float(Dw[-1])],
            "shared_shape_share_of_variance": float(s[0] ** 2 / np.sum(s ** 2)),
            "departure_share_of_variance": float(s[1] ** 2 / np.sum(s ** 2)),
            "abs_corr_departure_vs_exponent_signature": corr}


def check_G9():
    pif = 0.9
    grid = np.round(np.arange(0.02, 0.99, 0.02), 2)
    Ds = np.logspace(3, 9, 13)
    cv = curves(list(grid), Ds)
    exact = [float(grid[int(np.argmin([target(cv, w, pif)[j] for w in grid]))]) for j in range(len(Ds))]
    af, as_ = pif * C["fast"], (1 - pif) * C["slow"]
    bf, bs = BETA["fast"], BETA["slow"]
    mc = []
    for D in Ds:
        rhs = (bs * as_) / (bf * af) * D ** (bf - bs)
        lo, hi = 1e-9, 1 - 1e-9                     # h(w) = (1-w)^(bs+1) / w^(bf+1) is decreasing in w
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if (1 - mid) ** (bs + 1) / mid ** (bf + 1) > rhs:
                lo = mid
            else:
                hi = mid
        mc.append(float(0.5 * (lo + hi)))
    return {"target_pi_fast": pif, "D": Ds.tolist(), "w_fast_opt_exact_grid": exact, "w_fast_opt_mean_count": mc,
            "exact_never_increases": bool(np.all(np.diff(exact) <= 1e-12))}


if __name__ == "__main__":
    res = {"tau": TAU, "K_per_domain": KD, "alpha": ALPHA, "beta": BETA}
    for name, f in [("G6_G7", check_G6_G7), ("G8", check_G8), ("G9", check_G9)]:
        res[name] = f()
        print(name, json.dumps(res[name])[:3000], file=sys.stderr, flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
