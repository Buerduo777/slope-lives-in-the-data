"""Exact expected-loss computations for the quanta (Zipf-skill) model with a
decoupled training distribution.

Model (Michaud et al. 2023, Hutter 2021, Dohmatob et al. 2024):
  * skills k = 1..K, test frequency  p_k ∝ k^-(alpha+1)
  * training frequency               q_k ∝ k^-(gamma+1)   (or capped allocation)
  * a skill is learned iff it is seen at least tau times in training
  * test loss = total test mass of unlearned skills

With a training set of D i.i.d. draws from q, the count of skill k is
Binomial(D, q_k) ~ Poisson(D q_k), so the *expected* test loss is exactly
  E[L] = sum_k p_k * P(Poisson(D q_k) < tau).
No Monte Carlo sampling is needed.
"""
import json
import sys
import numpy as np
from scipy.special import zeta
from scipy.stats import poisson

K = 1_000_000          # explicit skills; mass beyond K is added analytically (always unlearned in our D range)
TAU = 100              # exposures needed to learn a skill
ALPHA = 0.3            # test-distribution tail exponent (p_k ∝ k^-(alpha+1))

k = np.arange(1, K + 1, dtype=np.float64)


def zipf(expo_plus_one):
    """Infinite-support Zipf restricted to k<=K (normalized by the zeta function)."""
    return k ** (-expo_plus_one) / zeta(expo_plus_one)


p = zipf(ALPHA + 1)
P_BEYOND = 1.0 - p.sum()   # test mass of skills k > K (never learned for D <= D_MAX)
D_MAX = 3e8


def expected_loss_iid(D, gamma):
    q = zipf(gamma + 1)
    return float(np.sum(p * poisson.cdf(TAU - 1, D * q)) + P_BEYOND)


def expected_loss_oracle(D):
    """Give exactly tau samples to each of the top floor(D/tau) skills."""
    n = int(D // TAU)
    return float(p[n:].sum() + P_BEYOND)


def expected_loss_capped(S, m):
    """Draw a raw pool of S natural samples (q = p), keep at most m copies per
    skill. Returns (training-set size, expected loss).  Uses expectations."""
    lam = S * p
    # E[min(Poisson(lam), m)] = sum_{j<m} P(X>j)
    kept = np.zeros_like(lam)
    for j in range(m):
        kept += poisson.sf(j, lam)
    D_kept = float(kept.sum()) + S * P_BEYOND   # skills beyond K: all samples kept (S*p_K << m)
    loss = float(np.sum(p * poisson.cdf(TAU - 1, lam)) + P_BEYOND)  # learned iff pool count >= tau
    return D_kept, loss


def asymptotic_iid(D, gamma):
    n = (D / (TAU * zeta(gamma + 1))) ** (1 / (gamma + 1))
    return min(1.0, n ** (-ALPHA) / (ALPHA * zeta(ALPHA + 1)))


def crossover_closed_form(gamma, alpha=ALPHA, tau=TAU):
    """D* where the gamma-curriculum overtakes the natural one (asymptotic form)."""
    za, zg = zeta(alpha + 1), zeta(gamma + 1)
    lnD = ((1 + alpha) * np.log(tau * zg) - (1 + gamma) * np.log(tau * za)) / (alpha - gamma)
    return float(np.exp(lnD))


def fit_slope(xs, ys):
    b, _ = np.polyfit(np.log(xs), np.log(ys), 1)
    return -b


if __name__ == "__main__":
    out = {"alpha": ALPHA, "tau": TAU, "K": K}
    Ds = np.logspace(3, np.log10(D_MAX), 34)
    gammas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
    curves = {}
    for g in gammas:
        curves[str(g)] = [expected_loss_iid(D, g) for D in Ds]
        print("gamma", g, "done", file=sys.stderr)
    oracle = [expected_loss_oracle(D) for D in Ds]
    out["Ds"] = Ds.tolist()
    out["curves"] = curves
    out["oracle"] = oracle

    # asymptotic slopes: fit over the last decade-and-a-half where loss is well above truncation floor
    slopes = {}
    for g in gammas:
        y = np.array(curves[str(g)])
        sel = (Ds >= 1e6) & (Ds <= D_MAX)
        slopes[str(g)] = {"fit": fit_slope(Ds[sel], y[sel]), "theory": ALPHA / (1 + g)}
    sel = (Ds >= 1e5) & (Ds <= D_MAX)
    slopes["oracle"] = {"fit": fit_slope(Ds[sel], np.array(oracle)[sel]), "theory": ALPHA}
    out["slopes"] = slopes

    # crossovers: numeric (exact expectation) vs closed form
    fine = np.logspace(3, np.log10(D_MAX), 111)
    nat = np.array([expected_loss_iid(D, ALPHA) for D in fine])
    cross = {}
    for g in [0.05, 0.1, 0.2]:
        y = np.array([expected_loss_iid(D, g) for D in fine])
        better = y < nat
        ups = np.where(better[1:] & ~better[:-1])[0]
        idx = int(ups[-1]) + 1 if len(ups) else None   # last switch to "flat is better"
        cross[str(g)] = {"numeric": float(fine[idx]) if idx is not None else None,
                         "closed_form": crossover_closed_form(g)}
    out["crossover"] = cross

    # optimal Zipf gamma as a function of D
    gam_grid = np.round(np.arange(0.02, 1.01, 0.02), 2)
    Dopt = np.logspace(3, np.log10(D_MAX), 12)
    gstar = []
    for D in Dopt:
        losses = [expected_loss_iid(D, g) for g in gam_grid]
        gstar.append(float(gam_grid[int(np.argmin(losses))]))
    out["gamma_star"] = {"D": Dopt.tolist(), "gamma": gstar}

    # head capping (dedup) from a natural pool
    pools = np.logspace(4, 10.5, 27)
    capped = [expected_loss_capped(S, TAU) for S in pools]
    out["capped"] = {"S": pools.tolist(), "D_kept": [c[0] for c in capped], "loss": [c[1] for c in capped]}

    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps({"slopes": slopes, "crossover": cross, "gamma_star": out["gamma_star"]}, indent=1))
