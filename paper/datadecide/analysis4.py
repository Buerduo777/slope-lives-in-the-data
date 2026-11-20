"""Analysis 4 (PREREGISTRATION_4.md): replication of analysis 2 on DataDecide downstream accuracy.

Usage: python analysis4.py <macro_avg.parquet> <out.json> [n_boot]
Runs the pre-registered calibration first and prints it, then the real analysis.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402  (single-thread BLAS settings, SIZES)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

S12 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M", "150M", "300M", "1B"]
S14 = ["4M", "6M", "8M", "10M", "14M", "16M", "20M", "60M", "90M", "150M", "300M", "530M", "750M", "1B"]
Z = 2.0
TASKS = ["arc_challenge", "arc_easy", "boolq", "csqa", "hellaswag", "openbookqa", "piqa", "socialiqa",
         "winogrande", "mmlu"]


def load(path, task, metric):
    df = pd.read_parquet(path, columns=["params", "data", "task", "step", "seed", "metrics"])
    df = df[df.task == task].copy()
    df["v"] = [json.loads(m)[metric] for m in df["metrics"]]
    fin = df.groupby(["data", "params", "seed"])["step"].max().rename("final").reset_index()
    dft = fin[fin.seed == "default"][["data", "params", "final"]].rename(columns={"final": "def_final"})
    fin = fin.merge(dft, on=["data", "params"])
    fin = fin[fin.final >= 0.95 * fin.def_final]
    df = df.merge(fin[["data", "params", "seed", "final"]], on=["data", "params", "seed"])
    df = df[df.step >= 0.9 * df.final]
    run = df.groupby(["data", "params", "seed"])["v"].mean().reset_index()
    g = run.groupby(["data", "params"])["v"]
    return sorted(run["data"].unique()), g.mean(), g.std(ddof=1), g.size()


def arrays(mean, std, n, recipes, sizes):
    M = np.array([[mean.loc[(r, s)] for s in sizes] for r in recipes])
    S = np.array([[std.loc[(r, s)] for s in sizes] for r in recipes])
    N = np.array([[n.loc[(r, s)] for s in sizes] for r in recipes], float)
    return M, S, N


def pairs_of(sizes):
    N = np.array([A.SIZES[s] for s in sizes])
    P = [(a, b) for a in range(len(N)) for b in range(a + 1, len(N))]
    return P, np.array([np.log(N[b] / N[a]) for a, b in P]), N


def counts(M, S, n, ids, sizes):
    R = len(ids)
    I, J = np.triu_indices(R, 1)
    keep = ids[I] != ids[J]
    I, J = I[keep], J[keep]
    gap = M[I] - M[J]
    se = np.sqrt(S[I] ** 2 / n[I] + S[J] ** 2 / n[J])
    sig = np.abs(gap) > Z * se
    sgn = np.sign(gap)
    P, ell, N = pairs_of(sizes)
    nab = np.array([np.sum(sig[:, a] & sig[:, b]) for a, b in P], float)
    vab = np.array([np.sum(sig[:, a] & sig[:, b] & (sgn[:, a] != sgn[:, b])) for a, b in P], float)
    return nab, vab, P, ell, N


def wls(x, y, w):
    m = w > 0
    if m.sum() < 2:
        return np.nan, np.nan
    X = np.column_stack([np.ones(m.sum()), x[m]])
    Wm = np.diag(w[m])
    return np.linalg.solve(X.T @ Wm @ X, X.T @ Wm @ y[m])


def stats(M, S, n, ids, sizes):
    nab, vab, P, ell, N = counts(M, S, n, ids, sizes)
    r = np.divide(vab, nab, out=np.zeros_like(vab), where=nab > 0)
    a, b = wls(ell, r, nab)
    small = np.array([N[j] <= 150e6 for i, j in P])
    tgt = np.array([N[j] == 1e9 for i, j in P])
    a2, b2 = wls(ell[small], r[small], nab[small])
    pred = np.sum(nab[tgt] * (a2 + b2 * ell[tgt])) / max(1, np.sum(nab[tgt]))
    obs = np.sum(vab[tgt]) / max(1, np.sum(nab[tgt]))
    names = [(sizes[i], sizes[j]) for i, j in P]
    le20 = [k for k, (x, y) in enumerate(names) if A.SIZES[x] <= 2e7 and A.SIZES[y] <= 2e7 and nab[k] > 0]
    to1b = {x: float(r[k]) for k, (x, y) in enumerate(names) if y == "1B" and A.SIZES[x] <= 2e7 and nab[k] > 0}
    return {"slope": b, "intercept": a, "true_reversals": float(vab.sum()), "sig_both": float(nab.sum()),
            "forecast_pred": pred, "forecast_obs": obs, "forecast_diff": obs - pred,
            "max_rate_within_4M_20M": float(max(r[le20])) if le20 else None, "rate_small_to_1B": to1b,
            "per_pair": {"a": [x for x, y in names], "b": [y for x, y in names], "n": nab.tolist(),
                         "v": vab.tolist(), "r": r.tolist()}}


def run(M, S, n, sizes, n_boot, seed=0):
    R = M.shape[0]
    ids = np.arange(R)
    res = stats(M, S, n, ids, sizes)
    rng = np.random.default_rng(seed)
    bs, bd = [], []
    for _ in range(n_boot):
        k = rng.integers(0, R, R)
        b = stats(M[k], S[k], n[k], ids[k], sizes)
        bs.append(b["slope"]); bd.append(b["forecast_diff"])
    bs, bd = np.array(bs), np.array(bd)
    bs, bd = bs[np.isfinite(bs)], bd[np.isfinite(bd)]
    res["slope_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["forecast_diff_ci95"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    lo, hi = res["slope_ci95"]
    res["verdict"] = "supported" if (res["slope"] > 0 and lo > 0) else (
        "contradicted" if (res["slope"] < 0 and hi < 0) else "inconclusive")
    res["forecast_verdict"] = "forecast consistent" if res["forecast_diff_ci95"][0] <= 0 <= res["forecast_diff_ci95"][1] \
        else "forecast fails"
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in res.items()}


def calibrate(M, S, n, sizes, reps=20):
    rng = np.random.default_rng(11)
    vbar = M.mean(0)
    c0 = vbar.min() - 0.01
    k150 = sizes.index("150M")
    su = float(np.std(np.log(np.maximum(M[:, k150] - c0, 1e-6))))   # spread of recipes in the same units
    out = []
    for _ in range(reps):
        u = rng.normal(0, su, M.shape[0])
        true = c0 + (vbar[None, :] - c0) * np.exp(u[:, None])
        draws = true[:, :, None] + rng.normal(0, 1, (M.shape[0], M.shape[1], 3)) * S[:, :, None]
        r = run(draws.mean(2), draws.std(2, ddof=1), n, sizes, 200, int(rng.integers(1e9)))
        out.append((r["verdict"], r["slope"], r["true_reversals"]))
    v = [o[0] for o in out]
    return {"supported": v.count("supported"), "contradicted": v.count("contradicted"), "reps": reps,
            "median_slope": float(np.median([o[1] for o in out])),
            "median_true_reversals": float(np.median([o[2] for o in out]))}


if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    n_boot = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    recipes, mean, std, cnt = load(path, "olmes_10_macro_avg", "primary_metric")
    M, S, n = arrays(mean, std, cnt, recipes, S12)
    assert np.all(n == 3)
    cal = calibrate(M, S, n, S12)
    print(f"CALIBRATION (intercept-only null, real noise): supported {cal['supported']}/{cal['reps']}, "
          f"contradicted {cal['contradicted']}/{cal['reps']}, median slope {cal['median_slope']:+.4f}, "
          f"median true reversals {cal['median_true_reversals']:.0f}", flush=True)
    R = {"calibration": cal, "primary": run(M, S, n, S12, n_boot, 0)}
    M14, S14_, n14 = arrays(mean, std, cnt, recipes, S14)
    R["S1_all14"] = run(M14, S14_, n14, S14, n_boot // 4, 1)
    r2, m2, s2, c2 = load(path, "olmes_10_macro_avg", "correct_prob_per_char")
    Mb, Sb, nb = arrays(m2, s2, c2, r2, S12)
    R["S2_correct_prob_per_char"] = run(Mb, Sb, nb, S12, n_boot // 4, 2)
    R["S3_per_task"] = {}
    for t in TASKS:
        rt, mt, st, ct = load(path, t, "primary_metric")
        Mt, St, nt = arrays(mt, st, ct, rt, S12)
        R["S3_per_task"][t] = run(Mt, St, nt, S12, n_boot // 4, 3)
    json.dump(R, open(out, "w"), indent=1)

    def line(name, v):
        print(f"{name:26s} slope={100*v['slope']:+.2f} pp/e-fold CI=[{100*v['slope_ci95'][0]:+.2f}, {100*v['slope_ci95'][1]:+.2f}] "
              f"true rev={v['true_reversals']:.0f}/{v['sig_both']:.0f} -> {v['verdict']} | forecast pred {100*v['forecast_pred']:.1f}% "
              f"obs {100*v['forecast_obs']:.1f}% ({v['forecast_verdict']}) | max 4M-20M {v['max_rate_within_4M_20M']}")
    line("PRIMARY (macro accuracy)", R["primary"])
    print("   rates from 4M-20M to 1B:", {k: round(100 * x, 1) for k, x in R["primary"]["rate_small_to_1B"].items()})
    line("S1 all 14 sizes", R["S1_all14"])
    line("S2 correct_prob_per_char", R["S2_correct_prob_per_char"])
    for t, v in R["S3_per_task"].items():
        line("S3 " + t, v)
