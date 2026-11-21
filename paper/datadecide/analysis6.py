"""Analysis 6 (PREREGISTRATION_6.md): a shared curve shape across sizes, and rankings within a single run.

Usage: python analysis6.py <ppl.parquet> <out.json> [B]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B2  # noqa: E402
import analysis3 as A3  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import revtest as RT  # noqa: E402

S12 = B2.SIZES12
RUNS = {"1B": (["default", "large aux 2", "large aux 3"], 704),
        "300M": (["default", "small aux 2", "small aux 3"], 320)}       # seeds, batch size (sequences of 2048)
STEPS_H6B = {"1B": [2500, 5000, 10000, 20000], "1B_six": [2500, 5000, 10000, 20000, 40000, 69369],
             "300M": [1250, 2500, 5000, 10000]}


def load_checkpoints(path, size, steps):
    seeds, batch = RUNS[size]
    df = pd.read_parquet(path)
    sets = [c for c in df.columns if c.startswith("eval/")]
    for c in sets:
        df[c] = np.log(df[c])
    df["MEAN"] = df[sets].mean(axis=1)
    df = df[(df.params == size) & df.seed.isin(seeds) & df.step.isin(steps)]
    per_seed = df.groupby(["data", "seed", "step"])["MEAN"].mean().reset_index()
    g = per_seed.groupby(["data", "step"])["MEAN"]
    mean, std, cnt = g.mean(), g.std(ddof=1), g.size()
    allr = sorted(per_seed["data"].unique())
    # Deviation (secondary analysis (ii) only, declared in the paper): some 300M runs lack one seed's evaluation at a
    # planned step; such recipes are dropped rather than substituting a different step.
    recipes = [r for r in allr if all(cnt.get((r, s), 0) == 3 for s in steps)]
    dropped = [r for r in allr if r not in recipes]
    M = np.array([[mean.loc[(r, s)] for s in steps] for r in recipes])
    S = np.array([[std.loc[(r, s)] for s in steps] for r in recipes])
    n = np.array([[cnt.loc[(r, s)] for s in steps] for r in recipes], float)
    assert len(allr) == 25 and np.all(n == 3)
    tokens = np.array(steps, float) * batch * 2048
    return recipes, M, S, n, tokens, dropped


def oriented_departure(M, S, n, ln):
    tc = RT.third_component(M, S, n, ln)
    g, sc = np.array(tc["profile"]), np.array(tc["recipe_scores"])
    if np.corrcoef(g, ln)[0, 1] < 0:          # orient: positive score = loss rises relative to the shared shape with N
        g, sc = -g, -sc
    tc["profile"], tc["recipe_scores"] = g.tolist(), sc.tolist()
    return tc


def filter_pair_directions(M, S, n, recipes):
    idx = {r: i for i, r in enumerate(recipes)}
    P = O = 0
    rows = []
    for fam in A3.PAIRS:
        for w, s in A3.PAIRS[fam]:
            p, o, _, _ = A3.directions(M, S, n, idx[w], idx[s])
            P += p
            O += o
            if p + o:
                rows.append({"weaker": w, "stronger": s, "predicted": p, "opposite": o})
    return {"predicted": P, "opposite": O, "pairs": rows}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    recipes, sets, mean, std, nseed = A.load(path)
    M, S, n = B2.arrays(mean, std, nseed, recipes, "MEAN")
    ln = np.log([A.SIZES[s] for s in S12])
    R = {}

    # ---- Question A: shared shape
    r = RT.shared_shape_test(M, S, n, B=B, seed=11)
    r["verdict"] = "shapes differ" if r["p"] < 0.05 else "a shared shape suffices at this precision"
    r["departure"] = oriented_departure(M, S, n, ln)
    r["departure"]["smooth"] = r["departure"]["smooth_R2_quadratic"] >= 0.5
    R["H6a_shared_shape"] = r
    print(f"H6a shared shape: RSS2={r['RSS2']:.1f} null median {r['null_median']:.1f} (95% {r['null_q95']:.1f}) "
          f"p={r['p']:.4f} -> {r['verdict']}; departure R2={r['departure']['smooth_R2_quadratic']:.2f}; "
          f"third component holds {100 * r['share_of_RSS2_in_third_component']:.0f}% of RSS2", flush=True)
    print("   departure profile (loss units, per size):",
          dict(zip(S12, np.round(r["departure"]["profile"], 4).tolist())), flush=True)
    keep = [k for k, s in enumerate(S12) if s != "20M"]
    r1 = RT.shared_shape_test(M[:, keep], S[:, keep], n[:, keep], B=B, seed=12)
    r1["departure"] = oriented_departure(M[:, keep], S[:, keep], n[:, keep], ln[keep])
    r1["verdict"] = "shapes differ" if r1["p"] < 0.05 else "a shared shape suffices at this precision"
    R["H6a_S_i_without_20M"] = r1
    print(f"   (i) without 20M: RSS2={r1['RSS2']:.1f} null median {r1['null_median']:.1f} p={r1['p']:.4f} -> "
          f"{r1['verdict']}; departure R2={r1['departure']['smooth_R2_quadratic']:.2f}", flush=True)
    R["H6a_S_ii_per_set"] = {}
    for c in sets:
        Mi, Si, ni = B2.arrays(mean, std, nseed, recipes, c)
        ri = RT.shared_shape_test(Mi, Si, ni, B=max(200, B // 4), seed=13)
        ri["departure_R2"] = oriented_departure(Mi, Si, ni, ln)["smooth_R2_quadratic"]
        name = c.split("/")[1].replace("-validation", "")
        R["H6a_S_ii_per_set"][name] = ri
        print(f"   (ii) {name:20s} RSS2/null median={ri['RSS2_over_null_median']:.2f} p={ri['p']:.4f} "
              f"departure R2={ri['departure_R2']:.2f}", flush=True)
    sc = dict(zip(recipes, r["departure"]["recipe_scores"]))
    diffs = [{"weaker": w, "stronger": s, "stronger_minus_weaker": sc[s] - sc[w]}
             for fam in A3.PAIRS for w, s in A3.PAIRS[fam]]
    R["H6a_S_iii_filter_pairs"] = {"positive": int(sum(d["stronger_minus_weaker"] > 0 for d in diffs)),
                                   "of": len(diffs), "pairs": diffs, "recipe_scores": sc}
    print(f"   (iii) stronger filter has the larger departure score in {R['H6a_S_iii_filter_pairs']['positive']} of "
          f"{len(diffs)} pairs (positive = loss rises relative to the shared shape as N grows)", flush=True)

    # ---- Question B: within a run
    for key, size in [("H6b_1B", "1B"), ("H6b_S_i_1B_six", "1B"), ("H6b_S_ii_300M", "300M")]:
        steps = STEPS_H6B["1B_six" if key == "H6b_S_i_1B_six" else size]
        rec_c, Mc, Sc, nc, tok, dropped = load_checkpoints(path, size, steps)
        assert rec_c == recipes or size == "300M", dropped
        rc = RT.rank_invariance_test(Mc, Sc, nc, B=B, seed=21, lnN=np.log(tok))
        rc.update({"steps": steps, "tokens_B": (tok / 1e9).round(2).tolist(), "recipes_used": len(rec_c),
                   "recipes_dropped_missing_checkpoint": dropped,
                   "verdict": "rankings change within the run" if rc["p"] < 0.05 else "inconclusive"})
        if key == "H6b_1B":
            rc["S_iii_filter_directions"] = filter_pair_directions(Mc, Sc, nc, rec_c)
        R[key] = rc
        print(f"{key}: steps {steps} ({len(rec_c)} recipes): T={rc['T']} null median {rc['null_median']:.0f} "
              f"(95% {rc['null_q95']:.0f}) p={rc['p']:.4f} -> {rc['verdict']}" + (f"; dropped {dropped}" if dropped else ""),
              flush=True)
    d = R["H6b_1B"]["S_iii_filter_directions"]
    print(f"   (iii) filter pairs within the 1B run: predicted {d['predicted']}, opposite {d['opposite']}; {d['pairs']}")
    json.dump(R, open(out, "w"), indent=1)
