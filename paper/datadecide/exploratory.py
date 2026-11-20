"""EXPLORATORY (not pre-registered): sensitivity of the Prediction-6 test to the loss floor.

The pre-registered shared-floor fit on 4M-90M placed the floor above the losses that 1B models
reach, so its exponents are not trustworthy. Here the floor E is fixed at values below every
observed 1B loss, exponents are fitted per recipe by least squares of ln(L - E) on ln N over
4M-90M, and the pre-registered pair construction, reversal criterion and logistic test are reused.
Usage: python exploratory.py <ppl.parquet> <out.json> [n_boot]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402  (sets single-thread BLAS before numpy)
import numpy as np  # noqa: E402


class FixedFloor:
    def __init__(self, E):
        self.E = E

    def __call__(self, L, N):
        lnN = np.log(N)
        e = np.array([-np.polyfit(lnN, np.log(row - self.E), 1)[0] for row in L])
        return {"E": self.E, "e": e}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    recipes, sets, mean, std, nseed = A.load(path)
    below150 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M"]
    L1b = np.array([mean.loc[(r, "1B"), "MEAN"] for r in recipes])
    res = {"min_1B_loss": float(L1b.min()), "grid": {}}
    for E in [0.0, 0.5, 1.0, 1.5, 2.0, 2.2, 2.4]:
        r = A.run_config(mean, std, nseed, recipes, "MEAN", below150, "150M", FixedFloor(E), n_boot, 7)
        r["verdict"] = A.verdict(r)
        res["grid"][str(E)] = {k: r[k] for k in ["E", "n_decided", "n_reversed", "coef_de", "ci95_de",
                                                 "frac_rev_de_pos", "frac_pre_de_pos", "verdict"]}
        res["grid"][str(E)]["exponent_median"] = float(np.median(list(r["exponents"].values())))
        g = res["grid"][str(E)]
        print(f"E={E:.1f}: reversed={g['n_reversed']} coef_de={g['coef_de']:+.2f} "
              f"CI=[{g['ci95_de'][0]:+.2f}, {g['ci95_de'][1]:+.2f}] P(de>0|rev)={g['frac_rev_de_pos']:.2f} "
              f"P(de>0|pres)={g['frac_pre_de_pos']:.2f} median exponent={g['exponent_median']:.3f} -> {g['verdict']}")
    json.dump(res, open(out, "w"), indent=1)
