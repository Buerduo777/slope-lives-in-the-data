"""Calibration of analysis 7 (PREREGISTRATION_7.md with amendment 1), run before the real analysis.

Synthetic one-curve families with the structure of F_DCLM (7 recipes) and F_Falcon (5 recipes): the 12 sizes, the 11
sets and the pooled seed-noise model.
- The curve: on each set, the mean of the cell means over all 25 recipes at each size, interpolated linearly in ln N,
  and extrapolated linearly beyond the ends. It falls with size on every set.
- Recipe r at size s sits at u = ln N_s + a_r + b_r (ln N_s - ln 63M) and takes the curve's value at u on every set,
  with a_r ~ N(0, 0.25^2) and b_r ~ N(0, b_sd^2), b_sd in {0.02, 0.06}.
- Power: in addition, each recipe gets an offset on 3 random sets, with a random sign, growing linearly in ln N from
  0 at 4M to delta at 1B, delta in {0.01, 0.02, 0.05}.
- Both tests (primary and same-size) run on every synthetic family, with B = 300.
- Criterion: at most 10 rejections (p < 0.05) in 100 null families, for each setting and each test.
- Noiseless check: with no noise and no direction component, U = U_same = 0 and the projection distance is 0.

Usage: python calibration7.py <ppl.parquet> <out.json> [reps]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis7 as A7  # noqa: E402  (imports analysis.py first: single-thread BLAS)
import analysis as A  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import revtest as RT  # noqa: E402

SIZES = A7.SIZES12
G = {}


def setup(path):
    d = A7.Data(path)
    G["lnN"] = np.log([A.SIZES[s] for s in SIZES])
    G["curve"] = np.array([np.mean([d.mean.loc[(r, s), d.sets].to_numpy() for r in d.recipes], 0) for s in SIZES])
    G["chol"], G["sigma"] = d.chol, d.sigma


def curve_at(u):
    lnN, Lb = G["lnN"], G["curve"]
    out = np.empty((len(u), Lb.shape[1]))
    for e in range(Lb.shape[1]):
        y = np.interp(u, lnN, Lb[:, e])
        s0 = (Lb[1, e] - Lb[0, e]) / (lnN[1] - lnN[0])
        s1 = (Lb[-1, e] - Lb[-2, e]) / (lnN[-1] - lnN[-2])
        lo, hi = u < lnN[0], u > lnN[-1]
        y[lo] = Lb[0, e] + s0 * (u[lo] - lnN[0])
        y[hi] = Lb[-1, e] + s1 * (u[hi] - lnN[-1])
        out[:, e] = y
    return out


def synth(R, b_sd, delta, rng, noise=True):
    lnN = G["lnN"]
    K, E = len(lnN), G["curve"].shape[1]
    a, b = rng.normal(0, 0.25, R), rng.normal(0, b_sd, R)
    u = lnN[None, :] + a[:, None] + b[:, None] * (lnN[None, :] - np.log(A7.N_MID))
    Ft = curve_at(u.ravel())                                   # rows: recipe-major, then size
    if delta > 0:
        ramp = (lnN - lnN[0]) / (lnN[-1] - lnN[0])
        for r in range(R):
            sets = rng.choice(E, 3, replace=False)
            Ft[r * K:(r + 1) * K, sets] += rng.choice([-1.0, 1.0]) * delta * ramp[:, None]
    rows = [(r, s) for r in range(R) for s in SIZES]
    row_sizes = [s for _, s in rows]
    n = np.full(Ft.shape, 3.0)
    S = np.array([G["sigma"][s] for s in row_sizes])
    M = A7.sim_means(Ft, row_sizes, G["chol"], n, rng) if noise else Ft
    return M, S, n, row_sizes, rows


def job(args):
    R, b_sd, delta, rep, B = args
    rng = np.random.default_rng([R, int(round(b_sd * 1000)), int(round(delta * 1000)), rep])
    M, S, n, row_sizes, rows = synth(R, b_sd, delta, rng)
    prim = A7.one_curve_test(M, S, n, row_sizes, G["chol"], B, rng)
    same = A7.same_size_test(A7.split_by_size(rows, M, S, n, SIZES), SIZES, G["chol"], B, rng)
    return {"R": R, "b_sd": b_sd, "delta": delta, "rep": rep, "U": prim["U"], "p": prim["p"],
            "U_same": same["U_same"], "p_same": same["p"]}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    B = 300
    setup(path)
    rng = np.random.default_rng(12345)
    checks = []
    for R in [7, 5]:
        M, S, n, row_sizes, rows = synth(R, 0.06, 0.0, rng, noise=False)
        U = RT.T_stat(M, S, n)
        dist = RT.closest_invariant(M, S, n)[2]
        Us = sum(RT.T_stat(m, s_, n_) for m, s_, n_ in A7.split_by_size(rows, M, S, n, SIZES))
        checks.append({"R": R, "U": int(U), "U_same": int(Us), "projection_distance": dist})
    assert all(c["U"] == 0 and c["U_same"] == 0 and c["projection_distance"] < 1e-12 for c in checks), checks
    print("noiseless checks passed:", checks, flush=True)

    tasks = [(R, b_sd, delta, rep, B) for R in [7, 5] for b_sd in [0.02, 0.06]
             for delta in [0.0, 0.01, 0.02, 0.05] for rep in range(reps)]
    with Pool(min(19, os.cpu_count()), initializer=setup, initargs=(path,)) as pool:
        res = pool.map(job, tasks, chunksize=1)

    summary = {}
    for R in [7, 5]:
        for b_sd in [0.02, 0.06]:
            for delta in [0.0, 0.01, 0.02, 0.05]:
                rs = [x for x in res if x["R"] == R and x["b_sd"] == b_sd and x["delta"] == delta]
                key = f"R{R}_bsd{b_sd}_delta{delta}"
                summary[key] = {"families": len(rs),
                                "reject_primary": int(sum(x["p"] < 0.05 for x in rs)),
                                "reject_same_size": int(sum(x["p_same"] < 0.05 for x in rs)),
                                "reject_both": int(sum(x["p"] < 0.05 and x["p_same"] < 0.05 for x in rs)),
                                "median_U": float(np.median([x["U"] for x in rs])),
                                "median_U_same": float(np.median([x["U_same"] for x in rs]))}
                print(key, summary[key], flush=True)
    nulls = [v for k, v in summary.items() if k.endswith("delta0.0")]
    calibrated = {"primary": all(v["reject_primary"] <= 0.1 * v["families"] for v in nulls),
                  "same_size": all(v["reject_same_size"] <= 0.1 * v["families"] for v in nulls)}
    json.dump({"B": B, "reps": reps, "noiseless_checks": checks, "summary": summary, "calibrated": calibrated,
               "runs": res}, open(out, "w"), indent=1)
    print("calibrated:", calibrated)
