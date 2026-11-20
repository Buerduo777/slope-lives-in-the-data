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
mp = RES / "main.json"
if mp.exists():
    ex = json.load(open(mp))
    p = np.array(ex["p_test"])
    a = ex["args"]
    runs = [r for r in ex["runs"] if r["cond"] != "capped"]
    low_cap = [dict(r, cond="capped_low") for r in ex["runs"] if r["cond"] == "capped"]
    cap_m = None
    if (RES / "capped4000.json").exists():
        c4 = json.load(open(RES / "capped4000.json"))
        cap_m = c4["args"]["cap"]
        runs += c4["runs"]
    conds = ["natural", "flat", "concentrated"] + (["capped"] if cap_m else [])
    ccol = {"natural": GRAY, "flat": BLUE, "concentrated": ORANGE, "capped": AQUA}
    clab = {"natural": rf"natural ($\gamma=\alpha={a['alpha']}$)", "flat": rf"flat ($\gamma={a['gamma_flat']}$)",
            "concentrated": rf"concentrated ($\gamma={a['gamma_conc']}$)", "capped": rf"capped ($m={cap_m}$)"}

    # neural learning curve per subtask, fitted on NATURAL runs only (task level):
    # err(c) = 0.5 * (1 - sigmoid((ln c - ln tau50) / w)), least squares on per-task test error
    cs, es = [], []
    for r in runs:
        if r["cond"] == "natural":
            cs += r["task_counts"]; es += r["task_err"]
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

    summary["experiment"] = {"tau50": float(np.exp(ltau)), "w": float(w), "cap_m": cap_m}
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    stats = {}
    for c in conds + ["capped_low"]:
        rs = [r for r in runs if r["cond"] == c] if c != "capped_low" else low_cap
        Dset = sorted(set(r["D"] for r in rs))
        mean = np.array([np.mean([r["best_err"] for r in rs if r["D"] == D]) for D in Dset])
        lo = np.array([np.min([r["best_err"] for r in rs if r["D"] == D]) for D in Dset])
        hi = np.array([np.max([r["best_err"] for r in rs if r["D"] == D]) for D in Dset])
        pred = np.array([np.mean([pred_err(r["task_counts"]) for r in rs if r["D"] == D]) for D in Dset])
        nlearn = np.array([np.mean([np.sum(np.array(r["task_err"]) < 0.1) for r in rs if r["D"] == D]) for D in Dset])
        Dset = np.array(Dset, float)
        fit = Dset >= 4000
        sl, ic = slope(Dset[fit], mean[fit])
        rng = np.random.default_rng(0)
        boot = [slope(Dset[fit], np.array([rng.choice([r["best_err"] for r in rs if r["D"] == D]) for D in Dset])[fit])[0]
                for _ in range(1000)]
        stats[c] = {"D": Dset.tolist(), "err_mean": mean.tolist(), "err_lo": lo.tolist(), "err_hi": hi.tolist(),
                    "pred": pred.tolist(), "n_learned": nlearn.tolist(), "slope": sl,
                    "slope_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "pred_slope": slope(Dset[fit], pred[fit])[0],
                    "pred_log_rmse": float(np.sqrt(np.mean((np.log(pred) - np.log(mean)) ** 2)))}
        if c == "capped_low":
            continue
        ax[0].fill_between(Dset, lo, hi, color=ccol[c], alpha=0.15, lw=0)
        ax[0].loglog(Dset, mean, "o", color=ccol[c], ms=4)
        ax[0].loglog(Dset[fit], np.exp(ic) * Dset[fit] ** (-sl), color=ccol[c], label=(f"capped m={cap_m}" if c == "capped" else c) + f": {sl:.2f}")
        ax[1].semilogx(Dset, nlearn, "o-", color=ccol[c], ms=4, label=clab[c])
    ax[0].set_xlabel("training-set size $D$"); ax[0].set_ylabel("test error (weighted by $p$)")
    ax[0].legend(fontsize=5.6, loc="upper right", title="data exponent", title_fontsize=5.6)
    ax[0].set_title("points: mean of 2 seeds; lines: power-law fits ($D \\geq 4000$)", fontsize=6.5, color=INK2)
    ax[1].set_xlabel("training-set size $D$"); ax[1].set_ylabel("subtasks learned (error < 0.1)")
    ax[1].legend(fontsize=5.6, loc="upper left")

    # cap sweep at the largest D
    sweep = sorted(RES.glob("capsweep_*.json"), key=lambda f: int(f.stem.split("_")[1]))
    if sweep:
        ms, me, mlo, mhi = [], [], [], []
        for f in sweep:
            sw = json.load(open(f)); e = [r["best_err"] for r in sw["runs"]]
            ms.append(sw["args"]["cap"]); me.append(np.mean(e)); mlo.append(min(e)); mhi.append(max(e))
        Dsw = json.load(open(sweep[0]))["runs"][0]["D"]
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
        summary["experiment"]["cap_sweep"] = {"D": Dsw, "m": ms, "err": me, "lo": mlo, "hi": mhi, "natural": nat_big}
    fig.tight_layout(); fig.savefig(FIG / "fig_experiment.pdf"); fig.savefig(FIG / "fig_experiment.png", dpi=160)
    summary["experiment"]["conditions"] = stats
    summary["experiment"]["theory_asymptotic"] = {
        "natural": a["alpha"] / (1 + a["alpha"]), "flat": a["alpha"] / (1 + a["gamma_flat"]),
        "concentrated": a["alpha"] / (1 + a["gamma_conc"]), "capped_ceiling": a["alpha"]}
    summary["experiment"]["seconds"] = ex["seconds"]

json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float)[:6000])
