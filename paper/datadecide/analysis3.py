"""Analysis 3 (PREREGISTRATION_3.md): does stronger quality filtering win early and lose late?

Usage: python analysis3.py <ppl.parquet> <out.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis as A  # noqa: E402
import analysis2 as B  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

D = "DCLM-Baseline"
F = "Falcon+CC"
PAIRS = {  # (weaker, stronger)
    "DCLM": [(D, f"{D} (QC {x})") for x in ["20%", "10%", "FW 10%", "7%, FW2", "7%, FW3", "FW 3%"]]
            + [(f"{D} (QC 20%)", f"{D} (QC {x})") for x in ["10%", "FW 10%", "7%, FW2", "7%, FW3", "FW 3%"]]
            + [(f"{D} (QC 10%)", f"{D} (QC {x})") for x in ["7%, FW2", "7%, FW3", "FW 3%"]]
            + [(f"{D} (QC FW 10%)", f"{D} (QC {x})") for x in ["7%, FW2", "7%, FW3", "FW 3%"]]
            + [(f"{D} (QC 7%, FW2)", f"{D} (QC 7%, FW3)")],
    "Falcon+CC": [(F, f"{F} (QC {x})") for x in ["20%", "10%", "Orig 10%", "Tulu 10%"]]
                 + [(f"{F} (QC 20%)", f"{F} (QC {x})") for x in ["10%", "Orig 10%", "Tulu 10%"]],
}
SMALL = ["4M", "6M", "8M", "10M", "14M", "16M", "20M"]


def directions(M, S, n, w, s):
    """Counts of predicted and opposite true reversals for weaker w, stronger s over all size pairs."""
    d = M[s] - M[w]                                  # < 0: stronger filter has lower loss
    se = np.sqrt(S[s] ** 2 / n[s] + S[w] ** 2 / n[w])
    sig = np.abs(d) > B.Z * se
    pred = opp = 0
    K = len(d)
    for a in range(K):
        for b in range(a + 1, K):
            if sig[a] and sig[b]:
                if d[a] < 0 < d[b]:
                    pred += 1
                elif d[a] > 0 > d[b]:
                    opp += 1
    return pred, opp, d, sig


def test(M, S, n, idx, families):
    rows, P, O, nets = [], 0, 0, []
    for fam in families:
        for w, s in PAIRS[fam]:
            p, o, d, sig = directions(M, S, n, idx[w], idx[s])
            P += p; O += o; nets.append(p - o)
            k_small = [B.SIZES12.index(x) for x in SMALL]
            rows.append({"family": fam, "weaker": w, "stronger": s, "predicted": p, "opposite": o,
                         "stronger_sig_better_small": int(np.sum((d[k_small] < 0) & sig[k_small])),
                         "weaker_sig_better_small": int(np.sum((d[k_small] > 0) & sig[k_small])),
                         "stronger_sig_better_1B": bool(d[-1] < 0 and sig[-1]),
                         "weaker_sig_better_1B": bool(d[-1] > 0 and sig[-1])})
    nets = np.array(nets)
    npos, nneg = int(np.sum(nets > 0)), int(np.sum(nets < 0))
    nz = npos + nneg
    p_up = float(binom.sf(npos - 1, nz, 0.5)) if nz else 1.0     # P(X >= npos)
    p_down = float(binom.sf(nneg - 1, nz, 0.5)) if nz else 1.0
    frac = P / (P + O) if (P + O) else None
    pairs_with_any = int(np.sum([(r["predicted"] + r["opposite"]) > 0 for r in rows]))
    if pairs_with_any < 5 or frac is None:
        verdict = "inconclusive"
    elif frac > 0.5 and p_up < 0.05:
        verdict = "supported"
    elif frac < 0.5 and p_down < 0.05:
        verdict = "contradicted"
    else:
        verdict = "inconclusive"
    small_s = sum(r["stronger_sig_better_small"] for r in rows)
    small_w = sum(r["weaker_sig_better_small"] for r in rows)
    big_s = sum(r["stronger_sig_better_1B"] for r in rows)
    big_w = sum(r["weaker_sig_better_1B"] for r in rows)
    return {"predicted": P, "opposite": O, "P": frac, "pairs_net_pos": npos, "pairs_net_neg": nneg,
            "sign_p_one_sided": p_up, "sign_p_other_side": p_down, "pairs_with_any_reversal": pairs_with_any,
            "verdict": verdict,
            "S2_small_stronger_better_share": small_s / (small_s + small_w) if (small_s + small_w) else None,
            "S2_1B_stronger_better_share": big_s / (big_s + big_w) if (big_s + big_w) else None,
            "rows": rows}


def unit_check():
    # stronger filter (index 1) better at small sizes, worse at large sizes -> predicted only
    K = len(B.SIZES12)
    M = np.zeros((2, K)); M[0] = 3.0; M[1] = 3.0 + np.linspace(-0.1, 0.1, K)
    S = np.full((2, K), 0.001); n = np.full((2, K), 3.0)
    p, o, _, _ = directions(M, S, n, 0, 1)
    assert p > 0 and o == 0, (p, o)


if __name__ == "__main__":
    unit_check()
    path, out = sys.argv[1], sys.argv[2]
    recipes, sets, mean, std, nseed = A.load(path)
    idx = {r: i for i, r in enumerate(recipes)}
    for fam in PAIRS:
        for w, s in PAIRS[fam]:
            assert w in idx and s in idx, (w, s)
    M, S, n = B.arrays(mean, std, nseed, recipes, "MEAN")
    R = {"primary": test(M, S, n, idx, ["DCLM", "Falcon+CC"])}
    R["S3_DCLM"] = test(M, S, n, idx, ["DCLM"])
    R["S3_FalconCC"] = test(M, S, n, idx, ["Falcon+CC"])
    R["S1_per_set"] = {}
    for c in sets:
        Mi, Si, ni = B.arrays(mean, std, nseed, recipes, c)
        R["S1_per_set"][c.split("/")[1].replace("-validation", "")] = test(Mi, Si, ni, idx, ["DCLM", "Falcon+CC"])
    # descriptive (added after the pre-registered run; no test statistic changes): per size, the share of
    # significant within-family comparisons in which the stronger filter has the lower loss
    share = []
    for k in range(len(B.SIZES12)):
        sb = wb = 0
        for fam in ["DCLM", "Falcon+CC"]:
            for w, s in PAIRS[fam]:
                d = M[idx[s], k] - M[idx[w], k]
                se = np.sqrt(S[idx[s], k] ** 2 / n[idx[s], k] + S[idx[w], k] ** 2 / n[idx[w], k])
                if abs(d) > B.Z * se:
                    sb += d < 0; wb += d > 0
        share.append({"size": B.SIZES12[k], "stronger_better": int(sb), "weaker_better": int(wb)})
    R["descriptive_per_size"] = share
    json.dump(R, open(out, "w"), indent=1)

    def line(name, v):
        fr = "n/a" if v["P"] is None else f"{v['P']:.2f}"
        print(f"{name:22s} predicted={v['predicted']:3d} opposite={v['opposite']:3d} P={fr} "
              f"pairs net+/net-={v['pairs_net_pos']}/{v['pairs_net_neg']} sign p={v['sign_p_one_sided']:.4f} "
              f"(other side {v['sign_p_other_side']:.4f}) -> {v['verdict']}")
    line("PRIMARY", R["primary"])
    print(f"   S2: stronger filter significantly better in {R['primary']['S2_small_stronger_better_share']:.2f} of significant "
          f"comparisons at 4M-20M, and in {R['primary']['S2_1B_stronger_better_share']} at 1B")
    line("S3 DCLM", R["S3_DCLM"]); line("S3 Falcon+CC", R["S3_FalconCC"])
    for k, v in R["S1_per_set"].items():
        line("S1 " + k, v)
