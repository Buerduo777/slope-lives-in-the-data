"""Analysis 5 (PREREGISTRATION_5.md): a self-calibrating test of rank invariance.

Usage: python analysis5.py <ppl.parquet> <macro_avg.parquet> <out.json> [B]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402  (single-thread BLAS settings, SIZES, perplexity loader)
import analysis2 as B2  # noqa: E402
import analysis4 as C  # noqa: E402
import numpy as np  # noqa: E402
import revtest as RT  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

S12 = C.S12
THR = 3.0
PREREG_REGIME = {"primary_metric": ["90M", "150M", "300M", "1B"],
                 "correct_prob_per_char": ["60M", "90M", "150M", "300M", "1B"]}
BANDS = [("4M-20M", 4e6, 20e6), ("20M-150M", 20e6, 150e6), ("150M-1B", 150e6, 1e9)]


def snr(M, S, n):
    return M.std(0, ddof=1) / np.sqrt(np.mean(S ** 2 / n, 0))


def informative(M, S, n, sizes):
    """Contiguous range of sizes ending at 1B with SNR >= THR."""
    v = snr(M, S, n)
    assert sizes[-1] == "1B"
    keep, k = [], len(sizes) - 1
    while k >= 0 and v[k] >= THR:
        keep.append(k)
        k -= 1
    return sorted(keep), v


def lnN(sizes):
    return np.log([A.SIZES[s] for s in sizes])


def band_design(ln):
    a, b = np.triu_indices(len(ln), 1)
    X = np.zeros((len(a), len(BANDS)))
    for j, (_, lo, hi) in enumerate(BANDS):
        X[:, j] = np.clip(np.minimum(ln[b], np.log(hi)) - np.maximum(ln[a], np.log(lo)), 0, None)
    return a, b, X


def density(M, S, n, ln):
    """Crossings per e-fold in each band: NNLS of the per-size-pair true-reversal rate on the e-folds it spans in each
    band, weighted by the number of comparisons significant at both sizes."""
    NAB, VAB = RT.pair_matrices(M, S, n)
    a, b, X = band_design(ln)
    nab, vab = NAB[a, b], VAB[a, b]
    m = nab > 0
    w = np.sqrt(nab[m])
    lam, _ = nnls(X[m] * w[:, None], (vab[m] / nab[m]) * w)
    covered = X.sum(0) > 0
    return np.where(covered, lam, np.nan)


def density_boot(M, S, n, ln, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    lam = density(M, S, n, ln)
    R = M.shape[0]
    bs = []
    for _ in range(n_boot):
        k = rng.integers(0, R, R)              # duplicated recipes have zero gaps and are never significant
        bs.append(density(M[k], S[k], n[k], ln))
    bs = np.array(bs)
    out = {}
    for j, (name, _, _) in enumerate(BANDS):
        if np.isnan(lam[j]):
            continue
        out[name] = {"per_efold": float(lam[j]), "ci95": [float(np.percentile(bs[:, j], 2.5)),
                                                          float(np.percentile(bs[:, j], 97.5))]}
    return out


def verdict(r):
    return "rankings change beyond noise" if r["p"] < 0.05 else "inconclusive"


if __name__ == "__main__":
    ppl, macro, out = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    R = {}
    acc = {}
    for metric in ["primary_metric", "correct_prob_per_char"]:
        rec, mean, std, cnt = C.load(macro, "olmes_10_macro_avg", metric)
        M, S, n = C.arrays(mean, std, cnt, rec, S12)
        assert np.all(n == 3)
        keep, v = informative(M, S, n, S12)
        sizes = [S12[k] for k in keep]
        assert sizes == PREREG_REGIME[metric], (metric, sizes)
        res = RT.rank_invariance_test(M[:, keep], S[:, keep], n[:, keep], B=B, seed=1 if metric == "primary_metric" else 2)
        res.update({"sizes": sizes, "snr": dict(zip(S12, np.round(v, 3).tolist()))})
        res["verdict"] = verdict(res)
        R["H5_accuracy" if metric == "primary_metric" else "S1_correct_prob_per_char"] = res
        acc[metric] = (M, S, n, keep)
    M, S, n, keep = acc["primary_metric"]
    R["S2_accuracy_12_sizes"] = RT.rank_invariance_test(M, S, n, B=B, seed=3)
    R["S2_accuracy_12_sizes"]["verdict"] = verdict(R["S2_accuracy_12_sizes"])
    print(f"H5 accuracy {R['H5_accuracy']['sizes']}: T={R['H5_accuracy']['T']} null median "
          f"{R['H5_accuracy']['null_median']:.0f} (95% {R['H5_accuracy']['null_q95']:.0f}) p={R['H5_accuracy']['p']:.4f}"
          f" -> {R['H5_accuracy']['verdict']}", flush=True)
    for k in ["S1_correct_prob_per_char", "S2_accuracy_12_sizes"]:
        r = R[k]
        print(f"{k}: T={r['T']} null median {r['null_median']:.0f} (95% {r['null_q95']:.0f}) p={r['p']:.4f} -> {r['verdict']}",
              flush=True)

    recipes, sets, mean, std, nseed = A.load(ppl)
    Mp, Sp, n_p = B2.arrays(mean, std, nseed, recipes, "MEAN")
    assert np.all(n_p == 3)
    r = RT.rank_invariance_test(Mp, Sp, n_p, B=B, seed=4, lnN=lnN(S12))
    r["verdict"] = verdict(r)
    R["S3_perplexity"] = r
    print(f"S3 perplexity: T={r['T']} null median {r['null_median']:.0f} (95% {r['null_q95']:.0f}) p={r['p']:.4f} -> "
          f"{r['verdict']}; S4 slope {r['slope']:+.4f} null median {r['slope_null_median']:+.4f} "
          f"(95% {r['slope_null_q95']:+.4f}) p={r['slope_p']:.4f}", flush=True)
    R["S3_per_set"] = {}
    for c in sets:
        Mi, Si, ni = B2.arrays(mean, std, nseed, recipes, c)
        ri = RT.rank_invariance_test(Mi, Si, ni, B=max(200, B // 4), seed=5)
        ri["verdict"] = verdict(ri)
        name = c.split("/")[1].replace("-validation", "")
        R["S3_per_set"][name] = ri
        print(f"   S3 {name:20s} T={ri['T']:4d} null median {ri['null_median']:.0f} (95% {ri['null_q95']:.0f})"
              f" p={ri['p']:.4f}", flush=True)

    R["E1_perplexity"] = density_boot(Mp, Sp, n_p, lnN(S12), 1000, 6)
    R["E1_accuracy"] = density_boot(M[:, keep], S[:, keep], n[:, keep], lnN([S12[k] for k in keep]), 1000, 7)
    for k in ["E1_perplexity", "E1_accuracy"]:
        print(k, {b: f"{100 * v['per_efold']:.2f}% [{100 * v['ci95'][0]:.2f}, {100 * v['ci95'][1]:.2f}] per e-fold"
                  for b, v in R[k].items()})
    json.dump(R, open(out, "w"), indent=1)
