"""Calibration of analysis2.py on synthetic losses with the real per-recipe, per-size seed noise.

null: intercept-only differences, L_r(N) = E0 + (Lbar(N) - E0) * exp(u_r)   -> rankings scale-invariant
alt:  exponents differ,          L_r(N) = E0 + (Lbar(N) - E0) * exp(u_r - d_r (ln N - ln N_mid))
Usage: python selftest2.py <ppl.parquet> [n_rep]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B  # noqa: E402
import numpy as np  # noqa: E402

if __name__ == "__main__":
    path = sys.argv[1]
    n_rep = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    recipes, sets, mean, std, nseed = A.load(path)
    M, S, n = B.arrays(mean, std, nseed, recipes, "MEAN")       # used only for Lbar and noise levels
    Lbar = M.mean(0)
    lnN = np.log([A.SIZES[s] for s in B.SIZES12])
    E0, su = 2.0, 0.15
    rng = np.random.default_rng(7)
    for scen, sd in [("null", 0.0), ("alt (sd of exponent differences 0.02)", 0.02), ("alt (0.04)", 0.04)]:
        verdicts, slopes, rev = [], [], []
        for _ in range(n_rep):
            u = rng.normal(0, su, len(recipes))
            d = rng.normal(0, sd, len(recipes))
            true = E0 + (Lbar[None, :] - E0) * np.exp(u[:, None] - d[:, None] * (lnN[None, :] - lnN.mean()))
            draws = true[:, :, None] + rng.normal(0, 1, (len(recipes), len(lnN), 3)) * S[:, :, None]
            Ms, Ss = draws.mean(2), draws.std(2, ddof=1)
            r = B.run(Ms, Ss, n, 200, int(rng.integers(1e9)), keep_pairs=False)
            verdicts.append(r["H1_verdict"]); slopes.append(r["H1_b"]); rev.append(r["total_true_reversals"])
        print(f"{scen:40s}: supported {verdicts.count('supported')}/{n_rep}, contradicted {verdicts.count('contradicted')}/{n_rep}, "
              f"median slope {np.median(slopes):+.4f}, median true reversals {np.median(rev):.0f}")
