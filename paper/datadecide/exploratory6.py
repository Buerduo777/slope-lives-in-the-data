"""EXPLORATORY (post hoc, not pre-registered): what the departure from a shared shape looks like.

Run after analysis6.py. Two questions, asked after seeing the results of analysis 6:
1. Does the leading departure from a shared curve shape have the form that an exponent difference produces?
   If L_r = E_r + B_r N^-(beta + d_r) and the shared shape is f = Lbar - E_bar (a power law with floor E_bar), then to
   first order the departure is proportional to (Lbar - E_bar) ln N, minus what an offset and a multiple of Lbar absorb.
   E_bar is not identified, so we scan it.
2. Per recipe, a floor E_r, a coefficient and an exponent deviation d_r around the average curve:
   L_r(N) = E_r + b_r (Lbar(N) - E_bar) (1 - d_r (ln N - c)), weighted least squares. For the 25 filter pairs of
   analysis 3, how often does the stronger filter have the larger d_r (steeper) and the higher E_r? Seed noise is
   propagated by a parametric bootstrap.
3. (Added later, same resamples, so the numbers above are unchanged.) How strongly does seed noise couple a corpus's
   estimated floor E_r and exponent deviation d_r? A correlation near 1 means the two counts are not independent.

Usage: python exploratory6.py <ppl.parquet> <results6.json> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B2  # noqa: E402
import analysis3 as A3  # noqa: E402
import numpy as np  # noqa: E402
import revtest as RT  # noqa: E402


def signature(Lbar, ln, Eb):
    h = (Lbar - Eb) * (ln - ln.mean())
    X = np.column_stack([np.ones_like(Lbar), Lbar])
    return h - X @ np.linalg.lstsq(X, h, rcond=None)[0]


def decompose(M, S, n, ln, Eb):
    Lbar, w = M.mean(0), 1 / np.mean(S ** 2 / n, 0)
    f = Lbar - Eb
    X = np.column_stack([np.ones_like(f), f, f * (ln - ln.mean())])
    coef = np.linalg.solve((X.T * w) @ X, (X.T * w) @ M.T)
    return coef[0], -coef[2] / coef[1]          # floor E_r, exponent deviation d_r (> 0: steeper)


if __name__ == "__main__":
    path, r6, out = sys.argv[1], sys.argv[2], sys.argv[3]
    recipes, sets, mean, std, nseed = A.load(path)
    M, S, n = B2.arrays(mean, std, nseed, recipes, "MEAN")
    ln = np.log([A.SIZES[s] for s in B2.SIZES12])
    Lbar = M.mean(0)
    g = np.array(json.load(open(r6))["H6a_shared_shape"]["departure"]["profile"])
    R = {"note": "exploratory, post hoc", "sizes": B2.SIZES12, "departure": g.tolist(), "signature_corr": {}}
    for Eb in [0.0, 1.0, 1.5, 2.0, 2.3, 2.5, 2.6]:
        R["signature_corr"][str(Eb)] = float(np.corrcoef(g, signature(Lbar, ln, Eb))[0, 1])
    h = signature(Lbar, ln, 2.0)
    R["signature_fitted_Ebar_2.0"] = (h * (h @ g) / (h @ h)).tolist()     # least-squares multiple, for plotting
    idx = {r: i for i, r in enumerate(recipes)}
    pairs = [(idx[w], idx[s]) for fam in A3.PAIRS for w, s in A3.PAIRS[fam]]
    rng = np.random.default_rng(0)
    R["filters"] = {}
    for Eb in [1.5, 2.0, 2.5]:
        Er, d = decompose(M, S, n, ln, Eb)
        obs = {"steeper": int(sum(d[s] > d[w] for w, s in pairs)), "higher_floor": int(sum(Er[s] > Er[w] for w, s in pairs)),
               "both": int(sum((d[s] > d[w]) and (Er[s] > Er[w]) for w, s in pairs))}
        boot = {k: [] for k in obs}
        errE, errd = [], []
        for _ in range(1000):
            Ms, Ss = RT.simulate(M, S, 3, rng)
            Er2, d2 = decompose(Ms, Ss, n, ln, Eb)
            errE.append(Er2 - Er)
            errd.append(d2 - d)
            boot["steeper"].append(sum(d2[s] > d2[w] for w, s in pairs))
            boot["higher_floor"].append(sum(Er2[s] > Er2[w] for w, s in pairs))
            boot["both"].append(sum((d2[s] > d2[w]) and (Er2[s] > Er2[w]) for w, s in pairs))
        R["filters"][str(Eb)] = {k: {"observed": v, "seed_noise_95": [int(np.percentile(boot[k], 2.5)),
                                                                       int(np.percentile(boot[k], 97.5))]}
                                 for k, v in obs.items()}
        R["filters"][str(Eb)]["of"] = len(pairs)
        errE, errd = np.array(errE), np.array(errd)
        R["filters"][str(Eb)]["floor_exponent_noise_corr_median"] = float(np.median(
            [np.corrcoef(errE[:, r], errd[:, r])[0, 1] for r in range(len(recipes))]))
        order = np.argsort(d)
        R["filters"][str(Eb)]["shallowest"] = [recipes[i] for i in order[:3]]
        R["filters"][str(Eb)]["steepest"] = [recipes[i] for i in order[-4:]]
    json.dump(R, open(out, "w"), indent=1)
    print("correlation of the departure with the exponent signature, by assumed shared floor:",
          {k: round(v, 3) for k, v in R["signature_corr"].items()})
    for Eb, v in R["filters"].items():
        print(f"E_bar={Eb}: stronger filter steeper {v['steeper']['observed']}/25 {v['steeper']['seed_noise_95']}, "
              f"higher floor {v['higher_floor']['observed']}/25 {v['higher_floor']['seed_noise_95']}, "
              f"both {v['both']['observed']}/25 {v['both']['seed_noise_95']}; steepest {v['steepest']}; shallowest {v['shallowest']}; "
              f"median noise correlation of floor and exponent estimates {v['floor_exponent_noise_corr_median']:.2f}")
