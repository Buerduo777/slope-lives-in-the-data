"""Calibration check for analysis.py on synthetic losses with the real DataDecide row structure.

Keeps only the structural columns (data, params, seed, step) of the real file and replaces every
perplexity with a synthetic value from L = E + A_r N^-e_r plus seed noise. Two scenarios:
  null:  equal exponents, different intercepts -> the primary test should not report 'supported'
  slope: different exponents                   -> the primary test should detect them
Usage: python selftest.py <ppl.parquet> [n_rep]
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402


def synth(struct, scenario, rng):
    recipes = sorted(struct["data"].unique())
    R = len(recipes)
    E = 2.0
    if scenario == "null":
        e = np.full(R, 0.30)
        A_ = 240 * np.exp(rng.normal(0, 0.03, R))
    else:
        # exponents spread enough for curves to cross between 150M and 1B; intercepts tied to
        # exponents so that steeper recipes start behind (the case a single-scale ablation misjudges)
        e = 0.30 + rng.normal(0, 0.03, R)
        A_ = 240 * np.exp(19.8 * (e - 0.30) + rng.normal(0, 0.03, R))
    seed_sd = 0.006                                   # run-to-run noise in final loss (nats)
    df = struct.copy()
    base = {}
    for (r, p, s), _ in df.groupby(["data", "params", "seed"]):
        i = recipes.index(r)
        base[(r, p, s)] = E + A_[i] * A.SIZES[p] ** (-e[i]) + rng.normal(0, seed_sd)
    L = np.array([base[(r, p, s)] for r, p, s in zip(df["data"], df["params"], df["seed"])])
    L = L + rng.normal(0, 0.002, len(df))             # checkpoint-to-checkpoint noise
    for c in [c for c in df.columns if c.startswith("eval/")]:
        df[c] = np.exp(L + rng.normal(0, 0.003, len(df)))
    return df


if __name__ == "__main__":
    path = sys.argv[1]
    n_rep = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    real = pd.read_parquet(path)
    struct = real[[c for c in real.columns if not c.startswith("__")]].copy()
    below150 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M"]
    rng = np.random.default_rng(123)
    tmpdir = tempfile.mkdtemp()                                   # the synthetic files are intermediates
    for scenario in ["null", "slope"]:
        out = {"primary": [], "pure": []}
        for rep in range(n_rep):
            df = synth(struct, scenario, rng)
            tmp = os.path.join(tmpdir, f"synth_{scenario}.parquet")
            df.to_parquet(tmp)
            recipes, sets, mean, std, nseed = A.load(tmp)
            p = A.run_config(mean, std, nseed, recipes, "MEAN", below150, "150M", A.fit_shared_floor, 100, rep)
            q = A.run_config(mean, std, nseed, recipes, "MEAN", below150, "150M", A.fit_pure_power, 100, rep)
            out["primary"].append((A.verdict(p), p["coef_de"], p["n_reversed"], p["E"]))
            out["pure"].append((A.verdict(q), q["coef_de"], q["n_reversed"]))
        for k, v in out.items():
            verdicts = [x[0] for x in v]
            coefs = [x[1] for x in v if x[1] is not None]
            print(f"{scenario:5s} {k:7s}: supported {verdicts.count('supported')}/{n_rep}, "
                  f"contradicted {verdicts.count('contradicted')}/{n_rep}, "
                  f"median coef_de {np.median(coefs):+.2f}, median reversed {np.median([x[2] for x in v]):.0f}"
                  + (f", median E {np.median([x[3] for x in v]):.2f} (true 2.00)" if k == "primary" else ""))
