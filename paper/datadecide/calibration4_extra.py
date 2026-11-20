"""Calibrations run after analysis 4 (not pre-registered), to understand why its calibration failed.

1. The continuous proxy correct_prob_per_char (secondary S2) under the same intercept-only null.
2. Significance from a noise level pooled over recipes at each size (about 50 degrees of freedom
   instead of 2), for downstream accuracy and, for comparison, for perplexity.
Usage: python calibration4_extra.py <macro_avg.parquet> <ppl.parquet> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B  # noqa: E402
import analysis4 as F  # noqa: E402
import numpy as np  # noqa: E402


def pooled(S):
    return np.repeat(np.sqrt(np.mean(S ** 2, axis=0, keepdims=True)), S.shape[0], axis=0)


def cal(M, S, n, sizes, use_pooled, reps=20, seed=11):
    rng = np.random.default_rng(seed)
    vbar = M.mean(0); c0 = vbar.min() - 0.01
    su = float(np.std(np.log(np.maximum(M[:, sizes.index("150M")] - c0, 1e-6))))
    sup, slopes = 0, []
    for _ in range(reps):
        u = rng.normal(0, su, M.shape[0])
        true = c0 + (vbar[None, :] - c0) * np.exp(u[:, None])
        draws = true[:, :, None] + rng.normal(0, 1, (M.shape[0], M.shape[1], 3)) * S[:, :, None]
        Ms, Ss = draws.mean(2), draws.std(2, ddof=1)
        if use_pooled:
            Ss = pooled(Ss)
        r = F.run(Ms, Ss, n, sizes, 200, int(rng.integers(1e9)))
        sup += r["verdict"] == "supported"; slopes.append(r["slope"])
    return {"supported": int(sup), "reps": reps, "median_slope": float(np.median(slopes))}


if __name__ == "__main__":
    mpath, ppath, out = sys.argv[1], sys.argv[2], sys.argv[3]
    res = {}
    rec, m, s, c = F.load(mpath, "olmes_10_macro_avg", "correct_prob_per_char")
    M, S, n = F.arrays(m, s, c, rec, F.S12)
    res["S2_correct_prob_per_char"] = F.calibrate(M, S, n, F.S12, reps=20)
    rec, m, s, c = F.load(mpath, "olmes_10_macro_avg", "primary_metric")
    M, S, n = F.arrays(m, s, c, rec, F.S12)
    res["accuracy_per_recipe_se"] = cal(M, S, n, F.S12, False)
    res["accuracy_pooled_se"] = cal(M, S, n, F.S12, True)
    recipes, sets, mean, std, nseed = A.load(ppath)
    Mp, Sp, npp = B.arrays(mean, std, nseed, recipes, "MEAN")
    res["perplexity_per_recipe_se"] = cal(Mp, Sp, npp, F.S12, False)
    res["perplexity_pooled_se"] = cal(Mp, Sp, npp, F.S12, True)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:28s} null supported {v['supported']}/{v['reps']}, median slope {100*v['median_slope']:+.2f} pp/e-fold")
