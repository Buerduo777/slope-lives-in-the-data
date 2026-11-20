"""Analysis 2 (PREREGISTRATION_2.md): do true rank reversals grow with the log scale gap?

Usage: python analysis2.py <ppl.parquet> <out.json> [n_boot]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import numpy as np  # noqa: E402

SIZES12 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M", "150M", "300M", "1B"]
Z = 2.0


def arrays(mean, std, nseed, recipes, col):
    M = np.array([[mean.loc[(r, s), col] for s in SIZES12] for r in recipes])
    S = np.array([[std.loc[(r, s), col] for s in SIZES12] for r in recipes])
    n = np.array([[nseed.loc[(r, s)] for s in SIZES12] for r in recipes], float)
    return M, S, n


def size_pairs():
    N = np.array([A.SIZES[s] for s in SIZES12])
    P = [(a, b) for a in range(len(N)) for b in range(a + 1, len(N))]
    ell = np.array([np.log(N[b] / N[a]) for a, b in P])
    return P, ell, N


def counts(M, S, n, ids):
    """Per size pair: n_ab (significant at both), v_ab (true reversals), s_a (significant at a)."""
    R = len(ids)
    I, J = np.triu_indices(R, 1)
    keep = ids[I] != ids[J]
    I, J = I[keep], J[keep]
    gap = M[I] - M[J]
    se = np.sqrt(S[I] ** 2 / n[I] + S[J] ** 2 / n[J])
    sig = np.abs(gap) > Z * se
    sgn = np.sign(gap)
    P, ell, _ = size_pairs()
    nab = np.array([np.sum(sig[:, a] & sig[:, b]) for a, b in P], float)
    vab = np.array([np.sum(sig[:, a] & sig[:, b] & (sgn[:, a] != sgn[:, b])) for a, b in P], float)
    sa = np.array([np.sum(sig[:, a]) for a, b in P], float)
    return nab, vab, sa


def wls(x, y, w):
    m = w > 0
    x, y, w = x[m], y[m], w[m]
    X = np.column_stack([np.ones_like(x), x])
    W = np.diag(w)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    return beta  # (a, b)


def stats(M, S, n, ids):
    P, ell, N = size_pairs()
    nab, vab, sa = counts(M, S, n, ids)
    r = np.divide(vab, nab, out=np.zeros_like(vab), where=nab > 0)
    out = {}
    out["H1_a"], out["H1_b"] = wls(ell, r, nab)
    small = np.array([N[b] <= 150e6 for a, b in P])
    tgt = np.array([N[b] == 1e9 for a, b in P])
    a2, b2 = wls(ell[small], r[small], nab[small])
    pred = np.sum(nab[tgt] * (a2 + b2 * ell[tgt])) / np.sum(nab[tgt])
    obs = np.sum(vab[tgt]) / np.sum(nab[tgt])
    out.update({"H2_a": a2, "H2_b": b2, "H2_pred": pred, "H2_obs": obs, "H2_diff": obs - pred})
    out["S2_a"], out["S2_b"] = wls(ell[tgt], r[tgt], nab[tgt])
    out["S3_share"] = float(np.sum(vab) / np.sum(sa))
    out["total_true_reversals"] = float(np.sum(vab))
    out["total_pairs_sig_both"] = float(np.sum(nab))
    out["per_pair"] = {"ell": ell.tolist(), "n": nab.tolist(), "v": vab.tolist(), "r": r.tolist(),
                       "a": [SIZES12[a] for a, b in P], "b": [SIZES12[b] for a, b in P],
                       "pred_small_fit": (a2 + b2 * ell).tolist()}
    return out


def run(M, S, n, n_boot, seed=0, keep_pairs=True):
    R = M.shape[0]
    ids = np.arange(R)
    res = stats(M, S, n, ids)
    rng = np.random.default_rng(seed)
    keys = ["H1_b", "H2_diff", "S2_b", "H2_pred", "H2_obs"]
    boot = {k: [] for k in keys}
    for _ in range(n_boot):
        k = rng.integers(0, R, R)
        b = stats(M[k], S[k], n[k], ids[k])
        for key in keys:
            boot[key].append(b[key])
    for key in keys:
        v = np.array(boot[key])
        v = v[np.isfinite(v)]
        res[key + "_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    lo, hi = res["H1_b_ci95"]
    res["H1_verdict"] = "supported" if (res["H1_b"] > 0 and lo > 0) else (
        "contradicted" if (res["H1_b"] < 0 and hi < 0) else "inconclusive")
    dlo, dhi = res["H2_diff_ci95"]
    res["H2_verdict"] = "forecast consistent" if dlo <= 0 <= dhi else "forecast fails"
    if not keep_pairs:
        res.pop("per_pair")
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res.items()}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    recipes, sets, mean, std, nseed = A.load(path)
    M, S, n = arrays(mean, std, nseed, recipes, "MEAN")
    assert np.all(n == 3), "expected three complete seeds at every size used"
    R = {"primary": run(M, S, n, n_boot, 0)}
    R["S1_per_set"] = {}
    for c in sets:
        Mi, Si, ni = arrays(mean, std, nseed, recipes, c)
        R["S1_per_set"][c.split("/")[1].replace("-validation", "")] = run(Mi, Si, ni, max(200, n_boot // 4), 1,
                                                                            keep_pairs=False)
    json.dump(R, open(out, "w"), indent=1)
    p = R["primary"]
    print(f"PRIMARY H1: slope b={p['H1_b']:+.4f} per unit ln-scale, CI=[{p['H1_b_ci95'][0]:+.4f}, {p['H1_b_ci95'][1]:+.4f}]"
          f" intercept a={p['H1_a']:+.4f} -> {p['H1_verdict']}; true reversals {p['total_true_reversals']:.0f}"
          f" of {p['total_pairs_sig_both']:.0f} pair-scale comparisons significant at both ends")
    print(f"H2 forecast of pooled 1B-target rate: predicted {p['H2_pred']:.4f} [{p['H2_pred_ci95'][0]:.4f}, {p['H2_pred_ci95'][1]:.4f}],"
          f" observed {p['H2_obs']:.4f}; diff CI=[{p['H2_diff_ci95'][0]:+.4f}, {p['H2_diff_ci95'][1]:+.4f}] -> {p['H2_verdict']}")
    print(f"S2 fixed 1B target: slope {p['S2_b']:+.4f} CI=[{p['S2_b_ci95'][0]:+.4f}, {p['S2_b_ci95'][1]:+.4f}];"
          f"  S3 share of true reversals among pairs significant at N_a: {p['S3_share']:.4f}")
    for k, v in R["S1_per_set"].items():
        print(f"  S1 {k:20s} b={v['H1_b']:+.4f} CI=[{v['H1_b_ci95'][0]:+.4f}, {v['H1_b_ci95'][1]:+.4f}] -> {v['H1_verdict']}"
              f"  (true reversals {v['total_true_reversals']:.0f})")
