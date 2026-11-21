"""Exact checks of the geometry results in the decoupled quanta model (theory note: paper/theory/geometry.md).

Same model and constants as theory_sim.py (K = 10^6 skills, tau = 100, test exponent alpha = 0.3). With D i.i.d.
training draws from q, the expected loss on an evaluation distribution p^e is exactly
    E[L_e] = sum_k p^e_k * P(Binomial(D, q_k) < tau) + (evaluation mass beyond K),
so every number below is an exact expectation (no sampling, no mean-count approximation).

Checks
  A  one curve: models trained on distributions that share one order of skills order every evaluation set the same
     way; a domain shift does not.
  C  exchange rates: the budget recipe B needs to match recipe A is a power law in A's budget, with exponent
     (1+gamma_B)/(1+gamma_A), the same on every evaluation set, and the exponents compose.
  D  floors: reweighting with full support leaves the floor unchanged; removing skills raises it, and tail
     truncation produces a reversal that is synchronized across evaluation sets.
  E  temperature: q ∝ p^(1/T) multiplies the data exponent by T; applied to clusters of skills instead of skills, the
     multiplier falls from T towards 1 as clusters stop sorting skills by frequency.

Usage: python theory_geometry.py <out.json>
"""
import json
import os
import sys

import numpy as np
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import theory_sim as base  # noqa: E402

K, TAU, ALPHA, k = base.K, base.TAU, base.ALPHA, base.k
p = base.p                                   # natural (test) distribution, Zipf with exponent 1 + alpha
EVEN = (k % 2 == 0)


def finite(w):
    """Normalize weights over the K explicit skills."""
    return w / w.sum()


def zipf_finite(expo_plus_one):
    return finite(k ** (-expo_plus_one))


def eval_set(w):
    """Evaluation distribution: weights over k <= K scaled to the explicit mass, plus mass beyond K (never learned)."""
    inside = p.sum()                         # same explicit mass for every set; the rest is a common constant
    return w / w.sum() * inside, 1.0 - inside


def profile(D, q):
    """P(skill k not learned) after D i.i.d. draws from q."""
    return binom.cdf(TAU - 1, int(round(D)), q)


def losses(D, q, evals):
    pr = profile(D, q)
    return np.array([float(pe @ pr + beyond) for pe, beyond in evals])


def fit_exponent(Ds, Ls):
    b, _ = np.polyfit(np.log(Ds), np.log(Ls), 1)
    return float(-b)


# ----------------------------------------------------------------------------- evaluation sets
EVALS = {
    "zipf_0.2": eval_set(k ** -1.2),
    "zipf_0.3": eval_set(p.copy()),
    "zipf_0.5": eval_set(k ** -1.5),
    "even_heavy": eval_set(p * np.where(EVEN, 1.6, 0.4)),
    "odd_heavy": eval_set(p * np.where(EVEN, 0.4, 1.6)),
}
ENAMES = list(EVALS)
EV = [EVALS[e] for e in ENAMES]


# ----------------------------------------------------------------------------- A: one curve
def check_A():
    nat = finite(p)
    trunc = finite(p * (k <= 2e4))
    hole = finite(p * ~((k >= 30) & (k <= 300)))
    recipes = {
        # ordered: non-increasing in the common skill order
        "zipf_0.1": (zipf_finite(1.1), "ordered"),
        "natural": (nat, "ordered"),
        "zipf_0.6": (zipf_finite(1.6), "ordered"),
        "truncated_2e4": (trunc, "ordered"),
        "junk_30pct": (0.7 * nat, "ordered"),          # 30% of draws carry no skill
        # not ordered
        "domain_shift": (finite(p * np.where(EVEN, 1.6, 0.4)), "unordered"),
        "hole_30_300": (hole, "unordered"),
    }
    Ds = np.logspace(3, 8.5, 23)
    pts = []
    for name, (q, kind) in recipes.items():
        for D in Ds:
            pts.append((name, kind, D, losses(D, q, EV)))
    L = np.array([x[3] for x in pts])
    kinds = [x[1] for x in pts]
    names = [x[0] for x in pts]
    n = len(pts)
    stats = {"ordered_pairs": 0, "ordered_disagree": 0, "other_pairs": 0, "other_disagree": 0,
             "ordered_max_rel": 0.0, "by_recipe_vs_natural": {}}
    for i in range(n):
        for j in range(i + 1, n):
            r = (L[i] - L[j]) / (0.5 * (L[i] + L[j]))
            mag = min(r.max(), -r.min())            # size of the smaller side of a disagreement
            dis = mag > 0.01
            if kinds[i] == "ordered" and kinds[j] == "ordered":
                stats["ordered_pairs"] += 1
                stats["ordered_disagree"] += int(dis)
                stats["ordered_max_rel"] = max(stats["ordered_max_rel"], float(max(mag, 0.0)))
            else:
                stats["other_pairs"] += 1
                stats["other_disagree"] += int(dis)
            if "natural" in (names[i], names[j]) and names[i] != names[j]:
                other = names[j] if names[i] == "natural" else names[i]
                d = stats["by_recipe_vs_natural"].setdefault(other, [0, 0])
                d[0] += 1
                d[1] += int(dis)
    stats["ordered_frac"] = stats["ordered_disagree"] / stats["ordered_pairs"]
    stats["other_frac"] = stats["other_disagree"] / stats["other_pairs"]
    return stats


# ----------------------------------------------------------------------------- C: exchange rates
def check_C():
    gammas = [0.1, 0.3, 0.6]
    grid = np.logspace(3, 10.5, 151)
    curves = {}
    for g in gammas:
        q = base.zipf(g + 1)                       # zeta-normalized, as in theory_sim.py
        curves[g] = np.array([losses(D, q, EV) for D in grid])       # (len(grid), n_evals)
    DA = np.logspace(5, 8, 13)
    out = {}
    for a, b in [(0.3, 0.1), (0.3, 0.6), (0.1, 0.6)]:
        per_eval = {}
        for e, ename in enumerate(ENAMES):
            la = np.interp(np.log(DA), np.log(grid), np.log(curves[a][:, e]))
            lb = np.log(curves[b][:, e])               # decreasing in D
            assert (-la).min() > (-lb).min() and (-la).max() < (-lb).max(), "match outside the grid"
            lnDB = np.interp(-la, -lb, np.log(grid))     # invert the decreasing curve
            slope, c = np.polyfit(np.log(DA), lnDB - np.log(DA), 1)
            per_eval[ename] = float(slope + 1)
        kap = (1 + b) / (1 + a)
        vals = np.array(list(per_eval.values()))
        out[f"{a}->{b}"] = {"kappa_theory": kap, "kappa_fit": per_eval,
                            "max_abs_dev_from_theory": float(np.max(np.abs(vals - kap))),
                            "spread_across_evals": float(vals.max() - vals.min())}
    k1 = out["0.3->0.1"]["kappa_fit"]["zipf_0.3"]
    k2 = out["0.1->0.6"]["kappa_fit"]["zipf_0.3"]
    k3 = out["0.3->0.6"]["kappa_fit"]["zipf_0.3"]
    out["composition"] = {"kappa_AB*kappa_BC": k1 * k2, "kappa_AC": k3, "abs_diff": abs(k1 * k2 - k3)}
    return out


# ----------------------------------------------------------------------------- D: floors and truncation
def check_D():
    nat = finite(p)
    trunc = finite(p * (k <= 2e4))
    hole = finite(p * ~((k >= 30) & (k <= 300)))
    Ds = np.logspace(3, 9, 31)
    Ln = np.array([losses(D, nat, EV) for D in Ds])
    Lt = np.array([losses(D, trunc, EV) for D in Ds])
    Lh = np.array([losses(D, hole, EV) for D in Ds])
    floors = {}
    for e, (pe, beyond) in enumerate(EV):
        floors[ENAMES[e]] = {"truncated_floor_theory": float(pe[k > 2e4].sum() + beyond),
                             "truncated_at_1e9": float(Lt[-1, e]),
                             "hole_floor_theory_minus_beyond": float(pe[(k >= 30) & (k <= 300)].sum()),
                             "hole_at_1e9_minus_natural": float(Lh[-1, e] - Ln[-1, e])}
    # where does truncation stop winning, per evaluation set?
    cross = {}
    for e in range(len(EV)):
        better = Lt[:, e] < Ln[:, e]
        idx = np.where(better[:-1] & ~better[1:])[0]
        cross[ENAMES[e]] = [float(Ds[i]) for i in idx]
    return {"floors": floors, "truncation_loses_after": cross}


# ----------------------------------------------------------------------------- E: temperature, skills vs clusters
def cluster_temperature(T, sigma, block, rng):
    """Temperature T over clusters: q_k ∝ p_k * P(c_k)^(1/T - 1). Clusters are consecutive blocks of `block` skills
    after sorting skills by ln p_k + sigma * noise (sigma = 0: clusters sort skills by frequency; large: random)."""
    score = np.log(p) + (sigma * rng.standard_normal(K) if sigma > 0 else 0.0)
    order = np.argsort(-score, kind="stable")
    cid = np.empty(K, dtype=np.int64)
    cid[order] = np.arange(K) // block
    mass = np.bincount(cid, weights=p)
    return finite(p * mass[cid] ** (1.0 / T - 1.0))


def check_E():
    Ds = np.logspace(6, np.log10(3e8), 12)
    e2 = [EVALS["zipf_0.3"]]

    def expo(q):
        return fit_exponent(Ds, [losses(D, q, e2)[0] for D in Ds])

    base_beta = expo(finite(p))
    out = {"beta_natural": base_beta, "skill_level": {}, "cluster_level_T1.2_block100": {}}
    for T in [1.1, 1.2]:
        b = expo(finite(p ** (1.0 / T)))
        out["skill_level"][str(T)] = {"beta": b, "ratio": b / base_beta, "theory_ratio": T}
    rng = np.random.default_rng(0)
    for sigma in [0.0, 0.5, 1.0, 2.0, 4.0, 1e6]:
        b = expo(cluster_temperature(1.2, sigma, 100, rng))
        out["cluster_level_T1.2_block100"][str(sigma)] = {"beta": b, "ratio": b / base_beta}
    return out


if __name__ == "__main__":
    res = {"K": K, "tau": TAU, "alpha": ALPHA, "evals": ENAMES}
    for name, f in [("A_one_curve", check_A), ("C_exchange_rates", check_C), ("D_floors", check_D),
                    ("E_temperature", check_E)]:
        res[name] = f()
        print(name, json.dumps(res[name], indent=1)[:2500], file=sys.stderr)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
