"""Calibration of the reweighting analysis (PREREGISTRATION_9.md), run before the experiment.

Synthetic loss curves at the six data sizes (5M to 160M tokens), three seeds each:
- natural sampling A: L(D) = E + a D^-beta, with E = 2.3, beta = 0.3 and a set so that L(5M) = 4.0;
- recipe B: L(D) = E + a_B D^-(m beta), with a_B set so that L_B(5M) = L_A(5M) + delta0 (delta0 = +0.05 for m >= 1,
  i.e. a flattened recipe that starts behind, and -0.05 for m < 1).
- Gaussian seed noise with SD sigma in {0.005, 0.01, 0.02} nats.
The test of analysis9.py is run with B = 1,000 replicates on 300 synthetic data sets per setting.
- Calibrated if, under m = 1 (equal exponents, a constant exchange rate), the one-sided test rejects in at most 10%
  of data sets for every sigma and both directions.
- Power is reported for m = 1.05, 1.1, 1.2 (predicted direction s > 0) and m = 0.95, 0.9 (s < 0).

Usage: python calibration9.py <out.json>
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis9 as A9  # noqa: E402

DS = np.array([5e6, 1e7, 2e7, 4e7, 8e7, 1.6e8])
E, BETA, L0 = 2.3, 0.3, 4.0


def curves(m, delta0):
    a = (L0 - E) * DS[0] ** BETA
    LA = E + a * DS ** -BETA
    aB = (L0 + delta0 - E) * DS[0] ** (m * BETA)
    LB = E + aB * DS ** -(m * BETA)
    return LA, LB


def job(args):
    m, sigma, sign, rep = args
    rng = np.random.default_rng([int(m * 1000), int(sigma * 1e4), rep, 99])
    delta0 = 0.05 if m >= 1 else -0.05
    LA, LB = curves(m, delta0)
    A = LA[None] + rng.standard_normal((3, len(DS))) * sigma
    B = LB[None] + rng.standard_normal((3, len(DS))) * sigma
    s_pool = float(np.sqrt((np.sum((A - A.mean(0)) ** 2) + np.sum((B - B.mean(0)) ** 2)) / (2 * 2 * len(DS))))
    r = A9.test(np.log(DS), A, B, s_pool, sign, rng, reps=1000)
    return {"m": m, "sigma": sigma, "sign": sign, "rep": rep, "s": r["s"], "p": r["p_one_sided"]}


if __name__ == "__main__":
    out = sys.argv[1]
    tasks = []
    for sigma in [0.005, 0.01, 0.02]:
        for m, sign in [(1.0, +1), (1.0, -1), (1.05, +1), (1.1, +1), (1.2, +1), (0.95, -1), (0.9, -1)]:
            tasks += [(m, sigma, sign, rep) for rep in range(300)]
    with Pool(min(19, os.cpu_count())) as pool:
        res = pool.map(job, tasks, chunksize=8)
    summ = {}
    for sigma in [0.005, 0.01, 0.02]:
        for m, sign in [(1.0, +1), (1.0, -1), (1.05, +1), (1.1, +1), (1.2, +1), (0.95, -1), (0.9, -1)]:
            rs = [x for x in res if x["m"] == m and x["sigma"] == sigma and x["sign"] == sign]
            key = f"sigma{sigma}_m{m}_sign{sign:+d}"
            summ[key] = {"datasets": len(rs), "rejection_rate": float(np.mean([x["p"] < 0.05 for x in rs])),
                         "median_s": float(np.nanmedian([x["s"] for x in rs])),
                         "theory_s": m - 1.0}
            print(key, summ[key], flush=True)
    calibrated = all(v["rejection_rate"] <= 0.10 for k, v in summ.items() if "_m1.0_" in k)
    json.dump({"summary": summ, "calibrated": calibrated}, open(out, "w"), indent=1)
    print("calibrated:", calibrated)
