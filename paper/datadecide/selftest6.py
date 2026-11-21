"""Calibration and power of the analysis-6 shared-shape test (PREREGISTRATION_6.md), on synthetic data with the real
seed noise of the 12 perplexity sizes.

Usage: python selftest6.py <ppl.parquet> <out.json> [reps] [B]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B2  # noqa: E402
import numpy as np  # noqa: E402
import revtest as RT  # noqa: E402
from multiprocessing import Pool  # noqa: E402

G = {}


def setup(ppl):
    recipes, sets, mean, std, nseed = A.load(ppl)
    M, S, n = B2.arrays(mean, std, nseed, recipes, "MEAN")
    lnN = np.log([A.SIZES[s] for s in B2.SIZES12])
    G.update(dict(Lbar=M.mean(0), S=S, n=n, R=M.shape[0], lnN=lnN))


def one(job):
    kind, par, rep, B = job
    rng = np.random.default_rng([1 if kind == "shared" else 2, int(par * 1e4), rep])
    R, Lbar, lnN = G["R"], G["Lbar"], G["lnN"]
    u = rng.normal(0, 0.15, R)
    if kind == "shared":                      # floors differ (SD par nats), one shared shape
        true = 2.0 + rng.normal(0, par, R)[:, None] + (Lbar[None] - 2.0) * np.exp(u[:, None])
    else:                                     # exponents differ (SD par)
        d = rng.normal(0, par, R)
        true = 2.0 + (Lbar[None] - 2.0) * np.exp(u[:, None] - d[:, None] * (lnN[None] - lnN.mean()))
    Ms, Ss = RT.simulate(true, G["S"], 3, rng)
    r = RT.shared_shape_test(Ms, Ss, G["n"], B=B, seed=int(rng.integers(2 ** 31)))
    r2 = RT.third_component(Ms, Ss, G["n"], lnN)["smooth_R2_quadratic"]
    return kind, par, r["p"] < 0.05, RT.T_stat(Ms, Ss, G["n"]), r2


if __name__ == "__main__":
    ppl, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    jobs = [("shared", 0.05, i, B) for i in range(reps)] + [("exponent", p, i, B) for p in [0.01, 0.02] for i in range(reps)]
    with Pool(min(20, os.cpu_count()), initializer=setup, initargs=(ppl,)) as pool:
        res = pool.map(one, jobs)
    R = {}
    for kind, par, rej, T, r2 in res:
        key = f"{kind}_sd_{par}"
        R.setdefault(key, {"reject": 0, "reps": 0, "T": [], "R2": []})
        R[key]["reject"] += int(rej)
        R[key]["reps"] += 1
        R[key]["T"].append(T)
        R[key]["R2"].append(r2)
    for key, v in R.items():
        v["median_true_reversals"] = float(np.median(v.pop("T")))
        v["median_departure_R2"] = float(np.median(v.pop("R2")))
        print(f"{key:20s} rejects {v['reject']:3d}/{v['reps']}  median true reversals {v['median_true_reversals']:.0f}"
              f"  median departure R2 {v['median_departure_R2']:.2f}")
    R["calibrated"] = R["shared_sd_0.05"]["reject"] <= 10
    print("calibrated (shared-shape null rejects <= 10/100):", R["calibrated"])
    json.dump(R, open(out, "w"), indent=1)
