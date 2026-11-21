"""Calibration and power of the analysis-5 test (PREREGISTRATION_5.md), on synthetic data with the real seed noise.

Usage: python selftest5.py <ppl.parquet> <macro_avg.parquet> <out.json> [reps] [B]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B2  # noqa: E402
import analysis4 as C  # noqa: E402
import numpy as np  # noqa: E402
import revtest as RT  # noqa: E402
from multiprocessing import Pool  # noqa: E402

G = {}
KINDS = ["a_acc12_analysis4_null", "b_ppl_analysis2_null", "c_ppl_five_tied_groups", "d_acc_informative"]


def setup(ppl, macro):
    recipes, sets, mean, std, nseed = A.load(ppl)
    Mp, Sp, n12 = B2.arrays(mean, std, nseed, recipes, "MEAN")
    r4, m4, s4, c4 = C.load(macro, "olmes_10_macro_avg", "primary_metric")
    Ma, Sa, na = C.arrays(m4, s4, c4, r4, C.S12)
    cols = [C.S12.index(s) for s in ["90M", "150M", "300M", "1B"]]
    lnN12 = np.log([A.SIZES[s] for s in C.S12])
    va, sa = Ma[:, cols], Sa[:, cols]
    G.update(dict(Lbar=Mp.mean(0), Sp=Sp, n12=n12, Ma=Ma, Sa=Sa, na=na, cols=cols, R=Mp.shape[0],
                  va=va, sa=sa, x4=lnN12[cols] - lnN12[cols].mean(),
                  spread=np.sqrt(np.maximum(va.std(0, ddof=1) ** 2 - np.mean(sa ** 2 / 3, 0), 1e-8))))


def generate(kind, par, rng):
    R = G["R"]
    if kind == "a_acc12_analysis4_null":
        vbar = G["Ma"].mean(0)
        c0 = vbar.min() - 0.01
        su = float(np.std(np.log(np.maximum(G["Ma"][:, C.S12.index("150M")] - c0, 1e-6))))
        return c0 + (vbar[None] - c0) * np.exp(rng.normal(0, su, R)[:, None]), G["Sa"], G["na"]
    if kind == "b_ppl_analysis2_null":
        return 2.0 + (G["Lbar"][None] - 2.0) * np.exp(rng.normal(0, 0.15, R)[:, None]), G["Sp"], G["n12"]
    if kind == "c_ppl_five_tied_groups":
        g = np.repeat(rng.normal(0, 0.15, 5), 5)[rng.permutation(R)]
        return 2.0 + (G["Lbar"][None] - 2.0) * np.exp(g[:, None]), G["Sp"], G["n12"]
    if kind == "d_acc_informative":          # par = SD of recipe trends in ln N (0: null)
        u, d = rng.normal(0, 1, R), rng.normal(0, par, R)
        z = u[:, None] + d[:, None] * G["x4"][None]
        z = (z - z.mean(0)) / z.std(0)
        return G["va"].mean(0)[None] + G["spread"][None] * z, G["sa"], np.full(G["sa"].shape, 3.0)
    raise ValueError(kind)


def one(job):
    kind, par, rep, B = job
    rng = np.random.default_rng([KINDS.index(kind), int(par * 1000), rep])
    true, S, n = generate(kind, par, rng)
    Ms, Ss = RT.simulate(true, S, 3, rng)
    r = RT.rank_invariance_test(Ms, Ss, n, B=B, seed=int(rng.integers(2 ** 31)))
    return kind, par, r["p"] < 0.05, r["T"]


if __name__ == "__main__":
    ppl, macro, out = sys.argv[1], sys.argv[2], sys.argv[3]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 500
    jobs = [(k, 0.0, i, B) for k in KINDS for i in range(reps)]
    jobs += [("d_acc_informative", p, i, B) for p in [0.1, 0.2, 0.3] for i in range(reps)]
    with Pool(min(20, os.cpu_count()), initializer=setup, initargs=(ppl, macro)) as pool:
        res = pool.map(one, jobs)
    R = {}
    for kind, par, rej, T in res:
        key = f"{kind}" + ("" if par == 0 else f"_trend_sd_{par}")
        R.setdefault(key, {"reject": 0, "reps": 0, "T": []})
        R[key]["reject"] += int(rej)
        R[key]["reps"] += 1
        R[key]["T"].append(T)
    for key, v in R.items():
        v["median_T"] = float(np.median(v.pop("T")))
        role = "NULL " if "trend" not in key else "POWER"
        print(f"{role} {key:45s} rejects {v['reject']:3d}/{v['reps']}  (median T {v['median_T']:.0f})")
    R["calibrated"] = all(v["reject"] <= 10 for k, v in R.items() if "trend" not in k)
    print("calibrated (every null rejects <= 10/100):", R["calibrated"])
    json.dump(R, open(out, "w"), indent=1)
