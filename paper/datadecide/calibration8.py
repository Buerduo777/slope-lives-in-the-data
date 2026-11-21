"""Calibration of analysis 8, H8a (PREREGISTRATION_8.md), run before the real analysis.

Synthetic CP arrays with m_true = 1, 2, 3 components: 25 recipes, 11 sets, the 12 real sizes.
- Size profiles g_d(s) = (N_s / 4M)^(-beta_d), with beta_d = 0.15, 0.35, 0.6.
- Recipe loadings from N(0, 0.08^2) nats; set loadings uniform in [0.5, 1.5], each with a random sign.
- The real pooled noise (means of three seeds), recentered over recipes.
The H8a procedure is run on each array with B = 50 and 3 starts per bootstrap refit (20 for the main fit).
Criterion: for each m_true, the true rank is rejected (m-hat > m_true) in at most 10% of the 50 arrays.
Power: the share of arrays with m-hat >= m_true.

Usage: python calibration8.py <ppl.parquet> <out.json> [arrays per m]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis7 as A7  # noqa: E402
import analysis8 as A8  # noqa: E402
import analysis as A  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

BETAS = [0.15, 0.35, 0.6]
G = {}


def setup(path):
    d = A7.Data(path)
    _, Y, W, chol = A8.arrays(d, A7.SIZES12)
    G.update(W=W, chol=chol, R=Y.shape[0], E=Y.shape[1],
             N=np.array([A.SIZES[s] for s in A7.SIZES12]))


def synth(m, rng):
    R, E, N = G["R"], G["E"], G["N"]
    Bl = rng.normal(0, 0.08, (R, m))
    Al = rng.uniform(0.5, 1.5, (E, m)) * rng.choice([-1.0, 1.0], (E, m))
    Gl = np.stack([(N / N[0]) ** -b for b in BETAS[:m]], axis=1)
    X = np.einsum("rd,ed,sd->res", Bl, Al, Gl)
    return A8.center(X + A8.boot_noise(G["chol"], R, rng))


def job(args):
    m_true, rep = args
    rng = np.random.default_rng([m_true, rep, 88])
    Y = synth(m_true, rng)
    mhat, tests, _ = A8.select_rank(Y, G["W"], G["chol"], B=50, seed=int(rng.integers(1e9)), max_rank=m_true + 2,
                                    starts_main=20, starts_boot=3)
    return {"m_true": m_true, "rep": rep, "m_hat": mhat, "p": [t["p"] for t in tests]}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    tasks = [(m, r) for m in [1, 2, 3] for r in range(reps)]
    with Pool(min(19, os.cpu_count()), initializer=setup, initargs=(path,)) as pool:
        res = pool.map(job, tasks, chunksize=1)
    summary = {}
    for m in [1, 2, 3]:
        rs = [x for x in res if x["m_true"] == m]
        summary[str(m)] = {"arrays": len(rs),
                           "true_rank_rejected": int(sum(x["m_hat"] > m for x in rs)),
                           "power_m_hat_ge_m_true": float(np.mean([x["m_hat"] >= m for x in rs])),
                           "m_hat_counts": {str(k): int(sum(x["m_hat"] == k for x in rs)) for k in range(1, m + 3)}}
        print(m, summary[str(m)], flush=True)
    calibrated = all(v["true_rank_rejected"] <= 0.1 * v["arrays"] for v in summary.values())
    json.dump({"summary": summary, "calibrated": calibrated, "runs": res}, open(out, "w"), indent=1)
    print("calibrated:", calibrated)
