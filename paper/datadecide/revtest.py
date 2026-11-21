"""Shared machinery for analyses 5 and 6: a self-calibrating test of rank invariance and a shared-shape test.

Rank-invariance test
--------------------
Null hypothesis: one ordering of the recipes holds at every scale (ties allowed).
Statistic: T, the number of true reversals: pairs of recipes and pairs of scales at which the difference is
significant (|gap| > 2 SE over seeds) at both scales with opposite signs, exactly as in analysis 2.
Null distribution: a parametric bootstrap from the closest rank-invariant configuration, i.e. one order of the recipes
(found by local search) and, at each scale, the isotonic regression of the recipe means onto that order. Seeds are
simulated with the real per-recipe, per-scale standard deviations. Ties created by the projection are the least
favourable case for a count of reversals, so the test is conservative near the null.

Shared-shape test
-----------------
Model: L[r, k] = a_r + b_r f_k (every recipe is an affine image of one common curve f; f is free).
With equal weights within a scale, the best fit has a closed form: weight each column by 1/SE_k, remove each row's
weighted mean, and keep the leading singular component. RSS2 is the sum of the remaining squared singular values.
Null distribution: parametric bootstrap from the fitted model with the real seed noise.
"""
import numpy as np
from scipy.optimize import isotonic_regression

Z = 2.0


# ----------------------------------------------------------------------------- reversals
def _pairs(R):
    return np.triu_indices(R, 1)


def signs(M, S, n):
    I, J = _pairs(M.shape[0])
    gap = M[I] - M[J]
    se = np.sqrt(S[I] ** 2 / n[I] + S[J] ** 2 / n[J])
    sig = np.abs(gap) > Z * se
    return sig & (gap > 0), sig & (gap < 0)


def T_stat(M, S, n):
    pos, neg = signs(M, S, n)
    return int(np.sum(pos.sum(1) * neg.sum(1)))


def pair_matrices(M, S, n):
    """K x K matrices: comparisons significant at both scales, and true reversals."""
    pos, neg = signs(M, S, n)
    p, q = pos.astype(float), neg.astype(float)
    s = p + q
    return s.T @ s, p.T @ q + q.T @ p


def wls_slope(lnN, M, S, n):
    """Analysis-2 statistic: WLS slope of the true-reversal rate on ln(N_b/N_a), weights = pairs significant at both."""
    NAB, VAB = pair_matrices(M, S, n)
    a, b = np.triu_indices(len(lnN), 1)
    nab, vab = NAB[a, b], VAB[a, b]
    ell = lnN[b] - lnN[a]
    m = nab > 0
    if m.sum() < 3:
        return np.nan
    r = vab[m] / nab[m]
    X = np.column_stack([np.ones(m.sum()), ell[m]])
    W = nab[m]
    return float(np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * r))[1])


# ----------------------------------------------------------------------------- closest rank-invariant configuration
def iso_fit(M, order):
    F = np.empty_like(M)
    for k in range(M.shape[1]):
        F[order, k] = isotonic_regression(M[order, k], increasing=True).x
    return F


def _dist(M, F, w):
    return float(np.sum(w[None, :] * (M - F) ** 2))


def closest_invariant(M, S, n, max_pass=30):
    """Local search (moves of one recipe to any position) for the order whose per-scale isotonic fit is closest to M,
    with each scale weighted by 1 / (pooled squared SE)."""
    w = 1.0 / np.mean(S ** 2 / n, axis=0)
    sd = M.std(0)
    sd[sd == 0] = 1.0
    order = list(np.argsort(((M - M.mean(0)) / sd).mean(1)))
    best = _dist(M, iso_fit(M, np.array(order)), w)
    for _ in range(max_pass):
        improved = False
        for r in list(order):
            rest = [x for x in order if x != r]
            cands = [rest[:j] + [r] + rest[j:] for j in range(len(order))]
            ds = [_dist(M, iso_fit(M, np.array(c)), w) for c in cands]
            j = int(np.argmin(ds))
            if ds[j] < best - 1e-12 * max(1.0, best):
                best, order, improved = ds[j], cands[j], True
        if not improved:
            break
    order = np.array(order)
    return iso_fit(M, order), order, best


def simulate(F, S, n_seeds, rng):
    draws = F[:, :, None] + rng.standard_normal(F.shape + (n_seeds,)) * S[:, :, None]
    return draws.mean(2), draws.std(2, ddof=1)


def rank_invariance_test(M, S, n, B=1000, seed=0, lnN=None):
    """Returns T, its null distribution summary and one-sided p-value; optionally the WLS slope and its null p."""
    rng = np.random.default_rng(seed)
    ns = int(round(n.flat[0]))
    assert np.all(n == ns)
    T = T_stat(M, S, n)
    F, order, dist = closest_invariant(M, S, n)
    Ts, bs = np.empty(B), np.empty(B)
    for i in range(B):
        Ms, Ss = simulate(F, S, ns, rng)
        Ts[i] = T_stat(Ms, Ss, n)
        if lnN is not None:
            bs[i] = wls_slope(lnN, Ms, Ss, n)
    out = {"T": T, "null_median": float(np.median(Ts)), "null_q95": float(np.quantile(Ts, 0.95)),
           "null_max": float(Ts.max()), "p": float((1 + np.sum(Ts >= T)) / (1 + B)), "B": B,
           "projection_distance": dist}
    if lnN is not None:
        b = wls_slope(lnN, M, S, n)
        bs = bs[np.isfinite(bs)]
        out.update({"slope": b, "slope_null_median": float(np.median(bs)), "slope_null_q95": float(np.quantile(bs, 0.95)),
                    "slope_p": float((1 + np.sum(bs >= b)) / (1 + len(bs)))})
    return out


# ----------------------------------------------------------------------------- shared shape
def _weighted_centered(M, S, n):
    sw = 1.0 / np.sqrt(np.mean(S ** 2 / n, axis=0))         # 1 / pooled SE per scale
    u = sw / np.linalg.norm(sw)
    Mt = M * sw[None, :]
    C = Mt - np.outer(Mt @ u, u)                              # remove each row's component along the intercept
    return C, Mt, u, sw


def shape_svd(M, S, n):
    C, Mt, u, sw = _weighted_centered(M, S, n)
    U, s, Vt = np.linalg.svd(C, full_matrices=False)
    return s, U, Vt, Mt, u, sw


def rss_rank(M, S, n, k=2):
    """Weighted RSS of the best model with an intercept and k-1 common shapes (k=2: shared shape)."""
    s = shape_svd(M, S, n)[0]
    return float(np.sum(s[k - 1:] ** 2))


def fit_shared_shape(M, S, n):
    s, U, Vt, Mt, u, sw = shape_svd(M, S, n)
    Ft = np.outer(Mt @ u, u) + s[0] * np.outer(U[:, 0], Vt[0])
    return Ft / sw[None, :]


def shared_shape_test(M, S, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ns = int(round(n.flat[0]))
    rss = rss_rank(M, S, n, 2)
    F = fit_shared_shape(M, S, n)
    null = np.empty(B)
    for i in range(B):
        Ms, Ss = simulate(F, S, ns, rng)
        null[i] = rss_rank(Ms, Ss, n, 2)
    s = shape_svd(M, S, n)[0]
    return {"RSS2": rss, "null_median": float(np.median(null)), "null_q95": float(np.quantile(null, 0.95)),
            "p": float((1 + np.sum(null >= rss)) / (1 + B)), "B": B, "RSS2_over_null_median": rss / float(np.median(null)),
            "singular_values": s.tolist(), "share_of_RSS2_in_third_component": float(s[1] ** 2 / np.sum(s[1:] ** 2))}


def third_component(M, S, n, lnN):
    """Scale profile of the leading departure from a shared shape, and how smooth it is in ln N
    (R^2 of a quadratic in ln N, unweighted over scales)."""
    s, U, Vt, Mt, u, sw = shape_svd(M, S, n)
    g = Vt[1] / sw                                            # back to loss units per scale
    X = np.column_stack([np.ones_like(lnN), lnN, lnN ** 2])
    beta, *_ = np.linalg.lstsq(X, g, rcond=None)
    res = g - X @ beta
    r2 = 1 - np.sum(res ** 2) / np.sum((g - g.mean()) ** 2)
    return {"profile": g.tolist(), "smooth_R2_quadratic": float(r2), "recipe_scores": (U[:, 1] * s[1]).tolist()}
