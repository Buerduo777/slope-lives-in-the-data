"""Analysis 7 (PREREGISTRATION_7.md): do all evaluation sets order the models the same way?

The rank-invariance machinery of analysis 5 (revtest.py), transposed: models (recipe x size) take the place of recipes,
and the 11 evaluation sets take the place of sizes.
- U = number of true disagreements (revtest.T_stat on the models x sets matrix).
- Null = closest one-curve configuration: one order of the models (revtest.closest_invariant: local search plus
  isotonic projection on each set).
- Null distribution = parametric bootstrap with the pooled seed-noise model: per size, standard deviations and
  correlations across sets pooled over all 25 recipes, treated as known.

Usage: python analysis7.py <ppl.parquet> <out.json> [B]
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402  (single-thread BLAS settings, SIZES, loader used for a consistency check)
import analysis2 as B2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import revtest as RT  # noqa: E402

SIZES12 = B2.SIZES12
_D, _F, _DO = "DCLM-Baseline", "Falcon+CC", "Dolma1.7"
FAMILIES = {
    "F_DCLM": [_D] + [f"{_D} (QC {x})" for x in ["10%", "20%", "7%, FW2", "7%, FW3", "FW 10%", "FW 3%"]],
    "F_Falcon": [_F] + [f"{_F} (QC {x})" for x in ["10%", "20%", "Orig 10%", "Tulu 10%"]],
    "F_Dolma": [_DO] + [f"{_DO} (no {x})" for x in ["Flan", "Reddit", "code", "math, code"]],
    "F_Mix": [_D, f"{_D} 25% / Dolma 75%", f"{_D} 50% / Dolma 50%", f"{_D} 75% / Dolma 25%", _DO],
}
CONTROL = {f"{_DO} (no code)": "dolma_stack", f"{_DO} (no math, code)": "dolma_stack",
           f"{_DO} (no Reddit)": "dolma_reddit"}
CONTROL_SIZES = ["150M", "300M", "1B"]
N_MID = 63e6


def short(c):
    return c.replace("eval/", "").replace("-validation/Perplexity", "")


# ----------------------------------------------------------------------------- data
def load_runs(path):
    """Per-run final log-perplexity on each set: complete runs only, mean over checkpoints with step >= 0.9 final."""
    df = pd.read_parquet(path)
    sets = [c for c in df.columns if c.startswith("eval/")]
    for c in sets:
        df[c] = np.log(df[c])
    fin = df.groupby(["data", "params", "seed"])["step"].max().rename("final").reset_index()
    dft = fin[fin.seed == "default"][["data", "params", "final"]].rename(columns={"final": "def_final"})
    fin = fin.merge(dft, on=["data", "params"])
    fin = fin[fin.final >= 0.95 * fin.def_final]
    df = df.merge(fin[["data", "params", "seed", "final"]], on=["data", "params", "seed"])
    df = df[df.step >= 0.9 * df.final]
    run = df.groupby(["data", "params", "seed"])[sets].mean().reset_index()
    return run, sets


class Data:
    def __init__(self, path):
        self.run, self.sets = load_runs(path)
        self.names = [short(c) for c in self.sets]
        self.recipes = sorted(self.run["data"].unique())
        g = self.run.groupby(["data", "params"])
        self.mean = g[self.sets].mean()
        self.sd = g[self.sets].std(ddof=1)
        self.n = g.size()
        # consistency with the loader of analyses 1-6
        _, _, mean0, _, nseed0 = A.load(path)
        assert np.allclose(mean0[self.sets].to_numpy(), self.mean.loc[mean0.index, self.sets].to_numpy())
        assert (nseed0 == self.n.loc[nseed0.index]).all()
        self.Sig = self.pooled_cov(SIZES12)
        self.chol = {s: np.linalg.cholesky(self.Sig[s]) for s in SIZES12}
        self.sigma = {s: np.sqrt(np.diag(self.Sig[s])) for s in SIZES12}

    def pooled_cov(self, sizes):
        Sig = {}
        for s in sizes:
            sub = self.run[self.run.params == s]
            dev, dof = [], 0
            for r, grp in sub.groupby("data"):
                X = grp[self.sets].to_numpy()
                if len(X) >= 2:
                    dev.append(X - X.mean(0))
                    dof += len(X) - 1
            Dv = np.vstack(dev)
            Sig[s] = Dv.T @ Dv / dof
        return Sig

    def arrays(self, recipes, sizes, pooled=True):
        rows = [(r, s) for r in recipes for s in sizes]
        M = np.array([self.mean.loc[(r, s), self.sets].to_numpy() for r, s in rows])
        n = np.array([[float(self.n.loc[(r, s)])] * len(self.sets) for r, s in rows])
        if pooled:
            S = np.array([self.sigma[s] for _, s in rows])
        else:
            S = np.array([self.sd.loc[(r, s), self.sets].to_numpy() for r, s in rows])
        return rows, M, S, n


# ----------------------------------------------------------------------------- test
def sim_means(Fc, row_sizes, chol, n, rng):
    """Means of n seeds per model: Gaussian noise with the pooled covariance of the model's size."""
    L = np.stack([chol[s] for s in row_sizes])
    z = rng.standard_normal(Fc.shape)
    return Fc + np.einsum("mij,mj->mi", L, z) / np.sqrt(n[:, :1])


def one_curve_test(M, S, n, row_sizes, chol, B, rng):
    U = RT.T_stat(M, S, n)
    Fc, order, dist = RT.closest_invariant(M, S, n)
    Us = np.array([RT.T_stat(sim_means(Fc, row_sizes, chol, n, rng), S, n) for _ in range(B)])
    return {"U": int(U), "null_median": float(np.median(Us)), "null_q95": float(np.quantile(Us, 0.95)),
            "null_max": float(Us.max()), "p": float((1 + np.sum(Us >= U)) / (1 + B)), "B": B,
            "projection_distance": dist, "n_models": len(M)}


def split_by_size(rows, M, S, n, sizes):
    out = []
    for s in sizes:
        idx = [i for i, (_, ss) in enumerate(rows) if ss == s]
        out.append((M[idx], S[idx], n[idx]))
    return out


def same_size_test(parts, sizes, chol, B, rng):
    """Amendment 1: true disagreements only among recipes of the same size; null = closest common order of the recipes
    across sets at each size; bootstrap over all sizes jointly with the pooled noise model."""
    U = int(sum(RT.T_stat(M, S, n) for M, S, n in parts))
    Fs = [RT.closest_invariant(M, S, n)[0] for M, S, n in parts]
    Us = np.empty(B)
    for b in range(B):
        Us[b] = sum(RT.T_stat(sim_means(Fc, [s] * len(Fc), chol, n, rng), S, n)
                    for Fc, s, (_, S, n) in zip(Fs, sizes, parts))
    return {"U_same": U, "null_median": float(np.median(Us)), "null_q95": float(np.quantile(Us, 0.95)),
            "null_max": float(Us.max()), "p": float((1 + np.sum(Us >= U)) / (1 + B)), "B": B}


def holm(ps):
    keys = sorted(ps, key=ps.get)
    out, run_max = {}, 0.0
    for i, k in enumerate(keys):
        run_max = max(run_max, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run_max
    return out


# ----------------------------------------------------------------------------- H7a prediction 2
def disadvantage(d, abl, base, sizes):
    z = []
    for s in sizes:
        gap = d.mean.loc[(abl, s), d.sets].to_numpy() - d.mean.loc[(base, s), d.sets].to_numpy()
        se = d.sigma[s] * np.sqrt(1 / d.n.loc[(abl, s)] + 1 / d.n.loc[(base, s)])
        z.append(gap / se)
    return np.mean(z, 0)


# ----------------------------------------------------------------------------- secondary (iv), (v)
def family_of(r):
    for f, rs in FAMILIES.items():
        if f != "F_Mix" and r in rs:
            return f
    return r                                   # every other recipe is its own family


def synchronization(d, sizes):
    """Per recipe pair and size pair with >= 1 true reversal on some set: among sets separated at both sizes, the
    share reversing in the majority direction (per-cell SDs, as in analysis 5)."""
    K = len(sizes)
    Mx = {r: np.array([d.mean.loc[(r, s), d.sets].to_numpy() for s in sizes]) for r in d.recipes}
    Vx = {r: np.array([(d.sd.loc[(r, s), d.sets] ** 2 / d.n.loc[(r, s)]).to_numpy() for s in sizes])
          for r in d.recipes}
    groups = {}
    for i, r in enumerate(d.recipes):
        for r2 in d.recipes[i + 1:]:
            fa, fb = family_of(r), family_of(r2)
            key = fa if fa == fb else "across families"
            gap = Mx[r] - Mx[r2]
            sep = np.abs(gap) > RT.Z * np.sqrt(Vx[r] + Vx[r2])
            sg = np.sign(gap)
            for a in range(K):
                for b in range(a + 1, K):
                    both = sep[a] & sep[b]
                    rev = both & (sg[a] != sg[b])
                    if rev.sum() == 0:
                        continue
                    up = int(np.sum(rev & (sg[a] > 0)))
                    dn = int(np.sum(rev & (sg[a] < 0)))
                    groups.setdefault(key, []).append(max(up, dn) / both.sum())
    out = {}
    for k, v in groups.items():
        v = np.array(v)
        out[k] = {"units": int(len(v)), "median_share": float(np.median(v)), "mean_share": float(v.mean()),
                  "share_fully_synchronized": float(np.mean(v == 1.0))}
    return out


def disagreement_by_pair(M, S, n, names):
    pos, neg = RT.signs(M, S, n)
    p, q = pos.astype(float), neg.astype(float)
    C = p.T @ q + q.T @ p                      # [e, e']: pairs of models ordered oppositely by e and e'
    pairs = [(names[a], names[b], int(C[a, b])) for a in range(len(names)) for b in range(a + 1, len(names))]
    pairs.sort(key=lambda x: -x[2])
    per_set = {names[a]: int(C[a].sum()) for a in range(len(names))}
    return {"top_pairs": pairs[:8], "per_set": per_set}


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    d = Data(path)
    R = {"sets": d.names, "sizes": SIZES12, "B": B, "families": FAMILIES}

    def primary(fam, sizes=SIZES12, seed=0, pooled=True):
        rows, M, S, n = d.arrays(FAMILIES[fam] if isinstance(fam, str) else fam, sizes, pooled)
        if pooled:
            res = one_curve_test(M, S, n, [s for _, s in rows], d.chol, B, np.random.default_rng(seed))
        else:
            res = RT.rank_invariance_test(M, S, n, B=B, seed=seed)
            res["U"] = res.pop("T")
        return res, (rows, M, S, n)

    def same_size(fam, sizes=SIZES12, seed=0):
        rows, M, S, n = d.arrays(FAMILIES[fam] if isinstance(fam, str) else fam, sizes, True)
        return same_size_test(split_by_size(rows, M, S, n, sizes), sizes, d.chol, B, np.random.default_rng(seed))

    # H7a: positive control
    res, arr = primary("F_Dolma", seed=1)
    R_same_dolma = same_size("F_Dolma", seed=101)
    print("H7a same-size", R_same_dolma, flush=True)
    ctrl = {}
    for abl, pred in CONTROL.items():
        z = disadvantage(d, abl, _DO, CONTROL_SIZES)
        worst = d.names[int(np.argmax(z))]
        ctrl[abl] = {"predicted": pred, "observed": worst, "hit": worst == pred,
                     "z_by_set": dict(zip(d.names, np.round(z, 2).tolist()))}
    z = disadvantage(d, f"{_DO} (no Flan)", _DO, CONTROL_SIZES)
    ctrl[f"{_DO} (no Flan)"] = {"predicted": None, "observed": d.names[int(np.argmax(z))],
                                "z_by_set": dict(zip(d.names, np.round(z, 2).tolist()))}
    hits = sum(v["hit"] for k, v in ctrl.items() if v["predicted"])
    R["H7a"] = {"test": res, "prediction1_rejected": res["p"] < 0.05, "prediction2": ctrl,
                "prediction2_hits": hits, "pass": bool(res["p"] < 0.05 and hits >= 2),
                "same_size_test": R_same_dolma}
    R["H7a"]["disagreements"] = disagreement_by_pair(*arr[1:], d.names)
    print("H7a", json.dumps({k: R["H7a"][k] for k in ["prediction1_rejected", "prediction2_hits", "pass"]}),
          res, flush=True)

    # H7b: quality filters (amended: one curve rejected only if the primary and the same-size test both reject)
    tests, arrs, same = {}, {}, {}
    for i, fam in enumerate(["F_DCLM", "F_Falcon"]):
        tests[fam], arrs[fam] = primary(fam, seed=2 + i)
        same[fam] = same_size(fam, seed=102 + i)
        print(fam, tests[fam], same[fam], flush=True)
    adj = holm({f: t["p"] for f, t in tests.items()})
    adj_same = holm({f: t["p"] for f, t in same.items()})
    R["H7b"] = {}
    for fam in tests:
        R["H7b"][fam] = {"test": tests[fam], "p_holm": adj[fam], "primary_rejects": adj[fam] < 0.05,
                         "same_size_test": same[fam], "same_size_p_holm": adj_same[fam],
                         "same_size_rejects": adj_same[fam] < 0.05,
                         "one_curve_rejected": bool(adj[fam] < 0.05 and adj_same[fam] < 0.05),
                         "disagreements": disagreement_by_pair(*arrs[fam][1:], d.names)}
    R["H7b"]["reading"] = ("not interpretable as support for one curve (positive control failed)"
                           if not R["H7a"]["pass"] else "interpretable")

    # secondary analyses
    S2 = {}
    S2["i_per_cell_sd_independent_noise"] = {f: primary(f, seed=10 + i, pooled=False)[0]
                                             for i, f in enumerate(["F_Dolma", "F_DCLM", "F_Falcon"])}
    print("secondary i", S2["i_per_cell_sd_independent_noise"], flush=True)
    no20 = [s for s in SIZES12 if s != "20M"]
    S2["ii_without_20M"] = {f: primary(f, no20, seed=20 + i)[0] for i, f in enumerate(["F_Dolma", "F_DCLM", "F_Falcon"])}
    print("secondary ii", S2["ii_without_20M"], flush=True)
    S2["iv_synchronization"] = synchronization(d, SIZES12)
    print("secondary iv", S2["iv_synchronization"], flush=True)
    res, arr = primary("F_Mix", seed=30)
    S2["iii_F_Mix"] = {"test": res, "same_size_test": same_size("F_Mix", seed=130),
                       "disagreements": disagreement_by_pair(*arr[1:], d.names)}
    print("secondary iii F_Mix", res, S2["iii_F_Mix"]["same_size_test"], flush=True)
    R["secondary"] = S2
    json.dump(R, open(out, "w"), indent=1)       # save before the slow all-recipe run
    S2["iii_all_25"] = {"same_size_test": same_size(d.recipes, seed=131)}
    print("secondary iii all 25 same-size", S2["iii_all_25"]["same_size_test"], flush=True)
    json.dump(R, open(out, "w"), indent=1)
    res, arr = primary(d.recipes, seed=31)
    S2["iii_all_25"].update({"test": res, "disagreements": disagreement_by_pair(*arr[1:], d.names)})
    print("secondary iii all 25", res, flush=True)
    json.dump(R, open(out, "w"), indent=1)
