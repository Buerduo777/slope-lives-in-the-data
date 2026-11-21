"""EXPLORATORY (post hoc, not pre-registered): what do the filters change, set by set?

Run after analysis 7. For every recipe in F_DCLM, F_Falcon and F_Dolma, the difference from the family's parent
(DCLM-Baseline, Falcon+CC, Dolma1.7) on each of the 11 sets, in nats of log-perplexity (negative = better than the
parent), at 150M, 300M and 1B, with the standard error of the difference from the pooled seed noise of analysis 7.
Also, per recipe and size, the spread of the differences across sets after removing their mean: a difference that is
the same on every set is an intercept-like shift along one curve; spread across sets is a direction effect.

Usage: python exploratory7.py <ppl.parquet> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis7 as A7  # noqa: E402
import numpy as np  # noqa: E402

PARENT = {"F_DCLM": "DCLM-Baseline", "F_Falcon": "Falcon+CC", "F_Dolma": "Dolma1.7"}
SIZES = ["150M", "300M", "1B"]

if __name__ == "__main__":
    d = A7.Data(sys.argv[1])
    R = {"note": "exploratory, post hoc", "sets": d.names, "sizes": SIZES, "families": {}}
    for fam, parent in PARENT.items():
        F = {}
        for r in A7.FAMILIES[fam][1:]:
            F[r] = {}
            for s in SIZES:
                diff = d.mean.loc[(r, s), d.sets].to_numpy() - d.mean.loc[(parent, s), d.sets].to_numpy()
                se = d.sigma[s] * np.sqrt(1 / d.n.loc[(r, s)] + 1 / d.n.loc[(parent, s)])
                F[r][s] = {"diff": dict(zip(d.names, np.round(diff, 4).tolist())),
                           "se": dict(zip(d.names, np.round(se, 4).tolist())),
                           "mean_diff": float(diff.mean()),
                           "spread_across_sets": float(np.std(diff - diff.mean(), ddof=1)),
                           "sign_changes": bool(diff.max() > 2 * se[np.argmax(diff)] and
                                                diff.min() < -2 * se[np.argmin(diff)])}
        R["families"][fam] = F
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    for fam, F in R["families"].items():
        print(fam)
        for r, v in F.items():
            x = v["1B"]
            print(f"  {r:32s} 1B: mean {x['mean_diff']:+.3f}, spread across sets {x['spread_across_sets']:.3f}, "
                  f"better on some sets and worse on others beyond 2 SE: {x['sign_changes']}")
