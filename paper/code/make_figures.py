"""Build all paper figures and a numeric summary from results/*.json."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

ROOT = Path(sys.argv[1])
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

# validated categorical palette (slots 1-3) + neutral reference
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8f8d86"
INK2, GRID = "#52514e", "#e1e0d9"
plt.rcParams.update({
    "font.size": 7.5, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42,
})
summary = {}


def slope(x, y):
    b, a = np.polyfit(np.log(x), np.log(y), 1)
    return -b, a


# ------------------------------------------------------------------ theory
th = json.load(open(RES / "theory.json"))
Ds = np.array(th["Ds"])
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.45))
cols = {"0.05": BLUE, "0.1": "#5598e7", "0.3": GRAY, "0.8": ORANGE}
labels = {"0.05": r"$\gamma=0.05$ (flatter)", "0.1": r"$\gamma=0.1$", "0.3": r"$\gamma=\alpha=0.3$ (natural)", "0.8": r"$\gamma=0.8$ (concentrated)"}
for g, c in cols.items():
    ax[0].loglog(Ds, th["curves"][g], color=c, label=labels[g])
VALID = 3e7   # keep D/tau well below the explicit skill count K (avoids the "all skills learned" edge)
orc = np.array(th["oracle"]); ov = Ds <= VALID
ax[0].loglog(Ds[ov], orc[ov], color=AQUA, label=r"oracle bound $\propto D^{-\alpha}$")
ax[0].set_xlabel("training samples $D$"); ax[0].set_ylabel("expected test loss")
ax[0].legend(fontsize=5.8, loc="lower left")
ax[0].set_title("Reweighting the training tail", fontsize=7.5)

gs = th["gamma_star"]
ax[1].semilogx(gs["D"], gs["gamma"], "o-", color=BLUE, ms=4)
ax[1].axhline(th["alpha"], color=GRAY, lw=1)
ax[1].text(gs["D"][0], th["alpha"] + 0.02, r"test exponent $\alpha$", color=INK2, fontsize=6)
ax[1].set_xlabel("training samples $D$"); ax[1].set_ylabel(r"optimal training exponent $\gamma^*$")
ax[1].set_title("Optimal curriculum flattens with scale", fontsize=7.5)

cp = th["capped"]
Dk, Lc = np.array(cp["D_kept"]), np.array(cp["loss"])
S_pool = np.array(cp["S"])
cv_ = (Dk <= VALID) & (S_pool <= 8e9)   # keep S*p_K < tau/3 so skills beyond K stay unlearned
Dk, Lc = Dk[cv_], Lc[cv_]
nat = np.array(th["curves"]["0.3"])
ax[2].loglog(Ds, nat, color=GRAY, label="natural i.i.d.")
ax[2].loglog(Dk, Lc, color=AQUA, label=r"cap $m=\tau$ per skill")
ax[2].loglog(Ds[ov], orc[ov], color=AQUA, lw=1, alpha=0.5, label="oracle bound")
ax[2].set_xlim(Ds[0], Ds[-1]); ax[2].set_ylim(orc[ov].min() * 0.8, 1.2)
ax[2].set_xlabel("retained training samples"); ax[2].set_ylabel("expected test loss")
ax[2].legend(fontsize=5.8, loc="lower left")
ax[2].set_title("Capping attains the ceiling", fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig_theory.pdf"); fig.savefig(FIG / "fig_theory.png", dpi=160)

sel = (Dk >= 1e5)
cap_slope = slope(Dk[sel], Lc[sel])[0]
cap_local = [float(-np.polyfit(np.log(Dk[i:i+4]), np.log(Lc[i:i+4]), 1)[0]) for i in range(0, len(Dk) - 3, 3)]
oracle_slope = slope(Ds[(Ds >= 1e4) & ov], orc[(Ds >= 1e4) & ov])[0]
summary["theory"] = {"slopes": th["slopes"], "crossover": th["crossover"], "gamma_star": gs,
                     "capped_slope_vs_kept": cap_slope, "capped_local_slopes": cap_local,
                     "capped_D_kept": Dk.tolist(), "oracle_slope": oracle_slope, "alpha": th["alpha"]}

# ------------------------------------------------------------------ compute
a_, b0 = 0.34, 0.28
s0, s1 = a_ * b0 / (a_ + b0), a_ * a_ / (2 * a_)
C = np.logspace(18, 26, 200)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].loglog(C, (C / 1e18) ** -s0, color=GRAY, label=f"Chinchilla baseline, $s={s0:.3f}$")
ax[0].loglog(C, (3 * C / 1e18) ** -s0, color=ORANGE, label=r"intercept: fixed $3\times$ compute")
ax[0].loglog(C, (C / 1e18) ** -s1, color=BLUE, label=rf"slope: $\beta$ 0.28$\to$0.34, $s={s1:.3f}$")
cross = 1e18 * 10 ** (np.log10(3) * s0 / (s1 - s0))
mult = 10 ** (8 * s1 / s0) / 1e8
ax[0].plot([cross], [(cross / 1e18) ** -s1], "o", color=INK2, ms=4)
ax[0].annotate(f"crossover ≈ {cross:.1e} FLOPs", (cross, (cross / 1e18) ** -s1), xytext=(-6, -16),
               textcoords="offset points", ha="right", fontsize=6, color=INK2)
ax[0].set_xlabel("training compute (FLOPs)"); ax[0].set_ylabel("reducible loss (relative)")
ax[0].legend(fontsize=5.8, loc="lower left")
aa = np.array([0.450, 0.524, 0.578]); ratio = aa / (1 - aa)
names = ["DeepSeek\nearly", "DeepSeek\ncurrent", "OpenWebText2"]
ax[1].bar(range(3), ratio, width=0.45, color=BLUE)
for i, r in enumerate(ratio):
    ax[1].text(i, r + 0.03, f"{r:.2f}", ha="center", fontsize=6.5)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(names, fontsize=6.5)
ax[1].set_ylabel(r"implied $\beta/\alpha=a/(1-a)$"); ax[1].set_ylim(0, 1.6)
ax[1].grid(axis="x", visible=False)
ax[1].set_title("data quality (low → high)", fontsize=7, color=INK2)
fig.tight_layout(); fig.savefig(FIG / "fig_compute.pdf"); fig.savefig(FIG / "fig_compute.png", dpi=160)
summary["compute"] = {"s0": s0, "s1": s1, "crossover_flops": cross, "multiplier_at_1e26": mult,
                      "leverage": (a_ / b0) ** 2, "beta_over_alpha": ratio.tolist()}

# ------------------------------------------------------------------ experiment
xp = RES / "exp_v2.json"
if xp.exists():
    ex = json.load(open(xp))
    p = np.array(ex["p_test"])
    a = ex["args"]
    R = ex["runs"]
    KEY = "sel_err"                       # test error at the checkpoint selected on the validation set
    nseed = len(set(r["seed"] for r in R))
    Dmain = sorted(int(x) for x in a["Ds"].split(","))
    MAIN_CAP, LOW_CAP = 4000, 1500
    cname = {"natural": "natural", "flat": "flat", "concentrated": "concentrated",
             "capped": f"capped{MAIN_CAP}", "capped_low": f"capped{LOW_CAP}"}

    def runs_of(c):
        return [r for r in R if r["cond"] == cname[c] and r["D"] in Dmain]

    conds = ["natural", "flat", "concentrated", "capped"]
    ccol = {"natural": GRAY, "flat": BLUE, "concentrated": ORANGE, "capped": AQUA}
    clab = {"natural": rf"natural ($\gamma=\alpha={a['alpha']}$)", "flat": rf"flat ($\gamma={a['gamma_flat']}$)",
            "concentrated": rf"concentrated ($\gamma={a['gamma_conc']}$)", "capped": rf"capped ($m={MAIN_CAP}$)"}

    # neural learning curve per subtask, fitted on NATURAL runs only (task level):
    # err(c) = 0.5 * (1 - sigmoid((ln c - ln tau50) / w)), least squares on per-task test error
    cs, es = [], []
    for r in runs_of("natural"):
        cs += r["task_counts"]; es += r["sel_task_err"]
    cs = np.maximum(np.array(cs, float), 0.5); es = np.array(es)

    def sse(t):
        e = 0.5 * (1 - 1 / (1 + np.exp(-(np.log(cs) - t[0]) / (abs(t[1]) + 1e-3))))
        return np.sum((e - es) ** 2)
    opt = minimize(sse, x0=[np.log(1000), 0.5], method="Nelder-Mead")
    ltau, w = opt.x[0], abs(opt.x[1]) + 1e-3

    def pred_err(counts):
        c = np.maximum(np.array(counts, float), 0.5)
        learned = 1 / (1 + np.exp(-(np.log(c) - ltau) / w))
        return 0.5 * np.sum(p * (1 - learned))

    def by_D(rs, key):
        Dset = sorted(set(r["D"] for r in rs))
        vals = [[r[key] for r in rs if r["D"] == D] for D in Dset]
        return np.array(Dset, float), vals

    RANGES = [(2000, 128000), (4000, 128000), (8000, 128000), (4000, 64000), (16000, 128000)]

    def fit_range(Dset, mean, lo, hi):
        m = (Dset >= lo) & (Dset <= hi)
        return slope(Dset[m], mean[m])[0]

    summary["experiment"] = {"tau50": float(np.exp(ltau)), "w": float(w), "cap_main": MAIN_CAP, "cap_low": LOW_CAP,
                             "n_seeds": nseed, "metric": KEY, "fit_ranges": RANGES}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    stats = {}
    for c in conds + ["capped_low"]:
        rs = runs_of(c)
        Dset, vals = by_D(rs, KEY)
        mean = np.array([np.mean(v) for v in vals]); lo = np.array([min(v) for v in vals]); hi = np.array([max(v) for v in vals])
        fit = Dset >= 4000
        sl, ic = slope(Dset[fit], mean[fit])
        seeds = sorted(set(r["seed"] for r in rs))
        per_seed = []
        for s_ in seeds:
            ys = np.array([[r[KEY] for r in rs if r["D"] == D and r["seed"] == s_][0] for D in Dset])
            per_seed.append(slope(Dset[fit], ys[fit])[0])
        proto = {}
        for key in ["sel_err", "final_err", "oracle_err"]:
            _, v2 = by_D(rs, key)
            m2 = np.array([np.mean(v) for v in v2])
            proto[key] = {"err_mean": m2.tolist(), "slope": slope(Dset[fit], m2[fit])[0]}
        gap = np.array([np.mean([r["sel_err"] - r["oracle_err"] for r in rs if r["D"] == D]) for D in Dset])
        pred = np.array([np.mean([pred_err(r["task_counts"]) for r in rs if r["D"] == D]) for D in Dset])
        nlearn = np.array([np.mean([np.sum(np.array(r["sel_task_err"]) < 0.1) for r in rs if r["D"] == D]) for D in Dset])
        stats[c] = {"D": Dset.tolist(), "err_mean": mean.tolist(), "err_lo": lo.tolist(), "err_hi": hi.tolist(),
                    "n_learned": nlearn.tolist(), "slope": sl, "slope_per_seed": per_seed,
                    "slope_by_range": [fit_range(Dset, mean, l_, h_) for l_, h_ in RANGES],
                    "protocols": proto, "sel_minus_oracle": gap.tolist(),
                    "pred": pred.tolist(), "pred_slope": slope(Dset[fit], pred[fit])[0],
                    "pred_log_rmse": float(np.sqrt(np.mean((np.log(pred) - np.log(mean)) ** 2)))}
        if c == "capped_low":
            continue
        ax[0].fill_between(Dset, lo, hi, color=ccol[c], alpha=0.15, lw=0)
        ax[0].loglog(Dset, mean, "o", color=ccol[c], ms=4)
        ax[0].loglog(Dset[fit], np.exp(ic) * Dset[fit] ** (-sl), color=ccol[c],
                     label=(f"capped m={MAIN_CAP}" if c == "capped" else c) + f": {sl:.2f}")
        ax[1].semilogx(Dset, nlearn, "o-", color=ccol[c], ms=4, label=clab[c])
    ax[0].set_xlabel("training-set size $D$"); ax[0].set_ylabel("test error (weighted by $p$)")
    ax[0].legend(fontsize=5.6, loc="upper right", title="data exponent", title_fontsize=5.6)
    ax[0].set_title(f"points: mean of {nseed} seeds; lines: power-law fits ($D \\geq 4000$)", fontsize=6.5, color=INK2)
    ax[1].set_xlabel("training-set size $D$"); ax[1].set_ylabel("subtasks learned (error < 0.1)")
    ax[1].legend(fontsize=5.6, loc="upper left")

    # cap sweep at the largest D (includes the m=1500 and m=4000 runs of the main series)
    Dsw = int(a["sweep_D"])
    sw = [r for r in R if r["cond"].startswith("capped") and r["D"] == Dsw]
    ms = sorted(set(r["cap"] for r in sw))
    me = [float(np.mean([r[KEY] for r in sw if r["cap"] == m_])) for m_ in ms]
    mlo = [float(min(r[KEY] for r in sw if r["cap"] == m_)) for m_ in ms]
    mhi = [float(max(r[KEY] for r in sw if r["cap"] == m_)) for m_ in ms]
    nat_big = stats["natural"]["err_mean"][stats["natural"]["D"].index(float(Dsw))]
    ax[2].fill_between(ms, mlo, mhi, color=AQUA, alpha=0.15, lw=0)
    ax[2].plot(ms, me, "o-", color=AQUA, ms=4, label="capped")
    ax[2].axhline(nat_big, color=GRAY, lw=1.4, label="natural (no cap)")
    ax[2].axvline(np.exp(ltau), color=INK2, lw=0.8)
    ax[2].text(np.exp(ltau) * 1.06, nat_big * 1.6, "threshold fitted\non natural runs", fontsize=5.5, color=INK2)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xticks([500, 1000, 2000, 4000, 8000]); ax[2].set_xticklabels(["500", "1k", "2k", "4k", "8k"])
    ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2].set_xlabel(f"per-task cap $m$  (D = {Dsw:,})"); ax[2].set_ylabel("test error")
    ax[2].legend(fontsize=5.6, loc="upper right")
    # crossing of the capped curve with natural sampling (log-linear interpolation in m)
    cross_m = None
    for i in range(len(ms) - 1):
        if (me[i] - nat_big) > 0 >= (me[i + 1] - nat_big):
            f_ = (np.log(me[i]) - np.log(nat_big)) / (np.log(me[i]) - np.log(me[i + 1]))
            cross_m = float(np.exp(np.log(ms[i]) + f_ * (np.log(ms[i + 1]) - np.log(ms[i]))))
    summary["experiment"]["cap_sweep"] = {"D": Dsw, "m": ms, "err": me, "lo": mlo, "hi": mhi, "natural": nat_big,
                                          "crossing_m": cross_m}
    fig.tight_layout(); fig.savefig(FIG / "fig_experiment.pdf"); fig.savefig(FIG / "fig_experiment.png", dpi=160)
    summary["experiment"]["conditions"] = stats
    summary["experiment"]["theory_asymptotic"] = {
        "natural": a["alpha"] / (1 + a["alpha"]), "flat": a["alpha"] / (1 + a["gamma_flat"]),
        "concentrated": a["alpha"] / (1 + a["gamma_conc"]), "capped_ceiling": a["alpha"]}
    summary["experiment"]["seconds"] = ex["seconds"]

    # the most frequent subtask under the low cap: fixed count, changing error
    low = runs_of("capped_low")
    head = []
    for D in Dmain:
        rr = [r for r in low if r["D"] == D]
        head.append({"D": D, "count": [r["task_counts"][0] for r in rr],
                     "err_mean": float(np.mean([r["sel_task_err"][0] for r in rr])),
                     "err_lo": float(min(r["sel_task_err"][0] for r in rr)),
                     "err_hi": float(max(r["sel_task_err"][0] for r in rr)),
                     "median_count": float(np.median(rr[0]["task_counts"])),
                     "n_at_cap": int(np.sum(np.array(rr[0]["task_counts"]) >= LOW_CAP))})
    mono = True
    for s_ in sorted(set(r["seed"] for r in low)):
        cnt = np.array([[r for r in low if r["D"] == D and r["seed"] == s_][0]["task_counts"] for D in Dmain])
        mono &= bool(np.all(np.diff(cnt, axis=0) >= 0))
    summary["experiment"]["low_cap_head_task"] = head
    summary["experiment"]["low_cap_counts_monotone_in_D"] = mono

    # diagnostics (validation-selected, 3 seeds): width, steps, weight decay
    diag = {}
    for f in sorted(RES.glob("diag_v2_*.json")):
        dj = json.load(open(f)); da = dj["args"]
        rows = {}
        for c_, D in sorted(set((r["cond"], r["D"]) for r in dj["runs"])):
                v = [r[KEY] for r in dj["runs"] if r["cond"] == c_ and r["D"] == D]
                base = [r[KEY] for r in R if r["cond"] == c_ and r["D"] == D]
                rows[f"{c_}@{D}"] = {"mean": float(np.mean(v)), "lo": float(min(v)), "hi": float(max(v)),
                                     "baseline_mean": float(np.mean(base)) if base else None}
        diag[f.stem] = {"width": da["width"], "steps": da["steps"], "wd": da["wd"], "seeds": da["seeds"], "rows": rows}
    summary["experiment"]["diagnostics"] = diag

    # ------------------------------------------------------------------ figure 1: the ranking flips with scale
    INK = "#2b2a27"

    def errs_at(cond, D):
        return np.array([r[KEY] for r in R if r["cond"] == cond and r["D"] == D])

    nat_mean = np.array([errs_at("natural", D).mean() for D in Dmain])
    fig, ax = plt.subplots(figsize=(4.9, 2.95))
    nat_rel = [100 * (errs_at("natural", D) / m_ - 1) for D, m_ in zip(Dmain, nat_mean)]
    ax.fill_between(Dmain, [x.min() for x in nat_rel], [x.max() for x in nat_rel], color=GRAY, alpha=0.18, lw=0)
    ax.plot(Dmain, np.zeros(len(Dmain)), color=GRAY, lw=1.6, label="natural sampling (baseline)")
    flip = {}
    for cond, name, col in [("concentrated", "concentrated", ORANGE), ("flat", "flat", BLUE),
                            (cname["capped"], "capped", AQUA)]:
        rel = [100 * (errs_at(cond, D) / m_ - 1) for D, m_ in zip(Dmain, nat_mean)]
        mean = np.array([x.mean() for x in rel])
        ax.fill_between(Dmain, [x.min() for x in rel], [x.max() for x in rel], color=col, alpha=0.15, lw=0)
        ax.plot(Dmain, mean, "o-", color=col, lw=1.6, ms=4.5, mec="white", mew=0.8, label=name)
        flip[name] = mean.tolist()
        ax.annotate(f"{mean[-1]:+.0f}%  {name}".replace("-", "−"), (Dmain[-1], mean[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=6.6, color=INK)
        ax.annotate(f"{mean[0]:+.0f}%".replace("-", "−"), (Dmain[0], mean[0]), xytext=(-6, 0),
                    textcoords="offset points", va="center", ha="right", fontsize=6.6, color=INK)
    ax.annotate("0%  natural", (Dmain[-1], 0), xytext=(7, 0), textcoords="offset points", va="center",
                ha="left", fontsize=6.6, color=INK)
    for x_, t_ in [(Dmain[0], "recipes are\nchosen here"), (Dmain[-1], "and used\nhere")]:
        ax.annotate(t_, (x_, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.2, color=INK2)
        ax.axvline(x_, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(Dmain); ax.set_xticklabels([f"{D // 1000}k" for D in Dmain])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(1350, 190000); ax.set_ylim(-47, 42)
    ax.set_xlabel("training-set size $D$")
    ax.set_ylabel("test error relative to\nnatural sampling (%)")
    ax.text(1500, -44, "lower is better", fontsize=6.0, color=INK2, ha="left", va="bottom")
    ax.legend(fontsize=6.0, loc="lower left", bbox_to_anchor=(0.0, 0.06), handlelength=1.6)
    fig.tight_layout(); fig.savefig(FIG / "fig_rankflip.pdf"); fig.savefig(FIG / "fig_rankflip.png", dpi=180)
    summary["experiment"]["relative_to_natural_pct"] = {"D": Dmain, **flip}

# ------------------------------------------------------------------ public pretraining runs (DataDecide)
r2p, r3p = ROOT / "datadecide" / "results2.json", ROOT / "datadecide" / "results3.json"
e7p = ROOT / "datadecide" / "exploratory7.json"
if r2p.exists() and r3p.exists() and e7p.exists():
    INK = "#2b2a27"
    R2 = json.load(open(r2p))["primary"]["per_pair"]
    R3 = json.load(open(r3p))["descriptive_per_size"]
    E7 = json.load(open(e7p))
    SZ = {"4M": 4e6, "6M": 6e6, "8M": 8e6, "10M": 1e7, "14M": 1.4e7, "16M": 1.6e7, "20M": 2e7, "60M": 6e7,
          "90M": 9e7, "150M": 1.5e8, "300M": 3e8, "1B": 1e9}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.22, 1, 0.92]})
    ramp = {"60M": "#a9c9f0", "150M": "#6aa3e6", "300M": "#2a78d6", "1B": "#163f78"}   # one hue, light -> dark
    for tgt, col in ramp.items():
        pts = sorted((SZ[a], 100 * r) for a, b, r in zip(R2["a"], R2["b"], R2["r"]) if b == tgt)
        xs, ys = zip(*pts)
        ax[0].plot(xs, ys, "o-", color=col, lw=1.5, ms=3.6, mec="white", mew=0.6, label=f"target {tgt}")
    small = [100 * r for a, b, r in zip(R2["a"], R2["b"], R2["r"]) if SZ[a] <= 2e7 and SZ[b] <= 2e7]
    ax[0].axvspan(3.4e6, 2.3e7, color=GRAY, alpha=0.10, lw=0)
    ax[0].text(3.6e6, 13.4, f"4M–20M among themselves:\nat most {max(small):.1f}% reversed",
               ha="left", va="top", fontsize=5.5, color=INK2)
    ax[0].set_xscale("log"); ax[0].set_xlim(3e6, 4.5e8); ax[0].set_ylim(-0.4, 14)
    ax[0].set_xticks([4e6, 2e7, 1e8, 3e8]); ax[0].set_xticklabels(["4M", "20M", "100M", "300M"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("decision scale (parameters)")
    ax[0].set_ylabel("pairs reversed at the target (%)")
    ax[0].legend(fontsize=5.4, loc="upper right", handlelength=1.3)
    ax[0].set_title("rankings change, mostly at scale", fontsize=7, color=INK2)
    order = ["dolma_reddit", "c4_en", "dolma_common-crawl", "dolma_books", "ice", "pile", "wikitext_103",
             "dolma_wiki", "dolma_stack", "m2d2_s2orc", "dolma_pes2o"]
    lab = ["Reddit", "C4", "CC", "books", "ICE", "Pile", "WikiText", "Wiki", "code", "S2ORC", "peS2o"]
    xs1 = np.arange(len(order))
    hl = {"DCLM-Baseline (QC 7%, FW2)": (BLUE, "DCLM, QC 7% FW2"),
          "Falcon+CC (QC Tulu 10%)": (ORANGE, "Falcon+CC, Tulu 10%")}
    ax[1].axhline(0, color=GRAY, lw=0.8)
    first = True
    for fam in ["F_DCLM", "F_Falcon"]:
        for r_, v in E7["families"][fam].items():
            if r_ in hl:
                continue
            ys1 = [v["1B"]["diff"][k_] for k_ in order]
            ax[1].plot(xs1, ys1, "-", color="#c3c2b7", lw=0.9, zorder=1, label="other 8 filters" if first else None)
            first = False
    for r_, (col, name) in hl.items():
        fam = "F_DCLM" if r_.startswith("DCLM") else "F_Falcon"
        ys1 = [E7["families"][fam][r_]["1B"]["diff"][k_] for k_ in order]
        ax[1].plot(xs1, ys1, "o-", color=col, lw=1.5, ms=3.2, mec="white", mew=0.5, zorder=3, label=name)
    ax[1].set_xticks(xs1); ax[1].set_xticklabels(lab, rotation=55, ha="right", fontsize=5.6)
    ax[1].set_xlim(-0.5, len(order) - 0.5)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_ylabel("filtered minus unfiltered\nat 1B (nats)")
    ax[1].legend(fontsize=5.0, loc="upper right", handlelength=1.4)
    ax[1].set_title("filters change what is learned", fontsize=7, color=INK2)
    xs = [SZ[d["size"]] for d in R3]
    ys = [100 * d["stronger_better"] / max(1, d["stronger_better"] + d["weaker_better"]) for d in R3]
    ax[2].axhline(50, color=GRAY, lw=1.0)
    ax[2].text(4.2e6, 51.5, "even split", fontsize=5.8, color=INK2)
    ax[2].plot(xs, ys, "o-", color=ORANGE, lw=1.5, ms=3.6, mec="white", mew=0.6)
    ax[2].set_xscale("log"); ax[2].set_ylim(0, 60)
    ax[2].set_xticks([4e6, 2e7, 1e8, 1e9]); ax[2].set_xticklabels(["4M", "20M", "100M", "1B"])
    ax[2].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2].set_xlabel("model size (parameters)")
    ax[2].set_ylabel("stronger filter has lower loss (%)")
    ax[2].set_title("stronger filters fall behind", fontsize=7, color=INK2)
    fig.tight_layout(w_pad=0.8); fig.savefig(FIG / "fig_datadecide.pdf"); fig.savefig(FIG / "fig_datadecide.png", dpi=180)

json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float)[:6000])
