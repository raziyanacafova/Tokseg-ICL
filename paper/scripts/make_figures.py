"""Figures of the paper (Fig. 2 and Fig. 3), built from the CSVs in results/main.

Usage (from the repository root):  python paper/scripts/make_figures.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "results", "main")      # tables produced by notebook 05
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.linewidth": 0.6, "lines.linewidth": 1.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
COL = {"C1": "#f47230", "C2": "#00b894", "C3": "#f2a600", "CL": "#ee7fac"}
MRK = {"C1": "s", "C2": "^", "C3": "D", "CL": "v"}
NAME = {"C1": "C1 demos re-segmented", "C2": "C2 query re-segmented", "C3": "C3 both", "CL": "CL length control"}

# ---------------------------------------------------------------- Fig. 2: pooled effects
s = pd.read_csv(f"{R}/behavioral_summary.csv")
s = s[s.cond != "C0"]


def pooled(df, col, lo, hi, scale):
    rows = []
    for (c, a), g in df.groupby(["cond", "alpha"]):
        se = (g[hi] - g[lo]) / 3.92
        m = g[col].mean()
        pse = np.sqrt((se ** 2).sum()) / len(g)
        rows.append((c, a, m * scale, (m - 1.96 * pse) * scale, (m + 1.96 * pse) * scale))
    return pd.DataFrame(rows, columns=["cond", "alpha", "m", "lo", "hi"])


acc = pooled(s, "dAcc", "dAcc_lo", "dAcc_hi", 100)
lp = pooled(s, "dLogP", "dLogP_lo", "dLogP_hi", 1)

fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85))
off = {"C1": -0.012, "C2": 0.0, "C3": 0.012, "CL": -0.024}
for ax, d, yl in ((axes[0], acc, r"$\Delta$Acc (pp)"), (axes[1], lp, r"$\Delta\log p$(gold)")):
    ax.axhline(0, color="#9a9a9a", lw=0.6)
    for c in ["C1", "C2", "C3", "CL"]:
        r = d[d.cond == c].sort_values("alpha")
        ax.errorbar(r.alpha + off[c], r.m, yerr=[r.m - r.lo, r.hi - r.m], color=COL[c], marker=MRK[c], ms=3.2,
                    capsize=1.5, elinewidth=0.7, lw=1.2, label=NAME[c])
    ax.set_xlabel(r"split rate $\alpha$")
    ax.set_ylabel(yl)
    ax.set_xticks([0.1, 0.25, 0.5, 1.0])
    ax.set_xticklabels([".10", ".25", ".50", "1.0"])
axes[0].set_title("(a) accuracy drop", pad=3)
axes[1].set_title("(b) gold-label log-prob drop", pad=3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.8)
fig.savefig(f"{OUT}/fig_pooled.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Fig. 3: task-vector cosine by layer (antonym)
cos = pd.read_csv(f"{R}/tv_cosine_by_layer.csv")
best = pd.read_csv(f"{R}/tv_injection_at_best_layer.csv").dropna(subset=["layer"]).groupby(["model", "task"]).layer.first()
models = [("meta-llama/Llama-3.1-8B", "Llama-3.1-8B"), ("Qwen/Qwen2.5-7B", "Qwen2.5-7B"), ("google/gemma-2-9b", "Gemma-2-9B")]
ramp = {"0.25": "#f9b48c", "0.5": "#f47230", "1.0": "#a8420f"}
fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.75), sharey=True)
for ax, (m, mn) in zip(axes, models):
    g = cos[(cos.model == m) & (cos.task == "antonym")]
    nl = g.layer.max()
    for a in ["0.25", "0.5", "1.0"]:
        r = g[g.pair == f"C0~C1@{a}"].sort_values("layer")
        ax.plot(r.layer / nl, r.cos, color=ramp[a], label=rf"C1, $\alpha$={a}")
    r = g[g.pair == "C0~CL@1.0"].sort_values("layer")
    ax.plot(r.layer / nl, r.cos, color=COL["CL"], ls=(0, (4, 1.5)), label=r"CL, $\alpha$=1.0")
    r = g[g.pair == "C0~C0alt"].sort_values("layer")
    ax.plot(r.layer / nl, r.cos, color="#6b6b6b", ls=(0, (1.5, 1.2)), label="noise floor (other demos)")
    L = best[(m, "antonym")]
    ax.axvline(L / nl, color="#2b2b2b", lw=0.6)
    ax.text(L / nl + 0.015, 0.905, rf"$\ell^*$={int(L)}", fontsize=6.5, color="#2b2b2b")
    ax.set_title(f"{mn} ({nl} layers)", pad=3)
    ax.set_xlabel("relative layer depth")
    ax.set_ylim(0.9, 1.003)
axes[0].set_ylabel("cosine to $v_{can}$")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="center right", frameon=False, handlelength=2.0, borderaxespad=0.2)
fig.tight_layout(rect=(0, 0, 0.8, 1), w_pad=0.6)
fig.savefig(f"{OUT}/fig_cosine.pdf")
plt.close(fig)
print(acc.round(2).to_string()); print(lp.round(3).to_string())

# ---------------------------------------------------------------- Fig. 4: dose-response per model and task (C1 vs CL)
MCOL = {"meta-llama/Llama-3.1-8B": "#257de0", "Qwen/Qwen2.5-7B": "#00a37a", "google/gemma-2-9b": "#9b5de5"}
MMRK = {"meta-llama/Llama-3.1-8B": "o", "Qwen/Qwen2.5-7B": "s", "google/gemma-2-9b": "^"}
tasks = [("sst2", "SST-2"), ("ag_news", "AG-News"), ("antonym", "Antonym"), ("country-capital", "Country-capital")]
s_all = pd.read_csv(f"{R}/behavioral_summary.csv")
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.85))
moff = {"meta-llama/Llama-3.1-8B": -0.015, "Qwen/Qwen2.5-7B": 0.0, "google/gemma-2-9b": 0.015}
for ax, (t, tn) in zip(axes, tasks):
    ax.axhline(0, color="#9a9a9a", lw=0.6)
    for m, mn in models:
        g = s_all[(s_all.model == m) & (s_all.task == t)]
        c1 = g[g.cond == "C1"].sort_values("alpha")
        cl = g[g.cond == "CL"].sort_values("alpha")
        ax.errorbar(c1.alpha + moff[m], c1.dLogP, yerr=[c1.dLogP - c1.dLogP_lo, c1.dLogP_hi - c1.dLogP], color=MCOL[m],
                    marker=MMRK[m], ms=3, capsize=1.3, elinewidth=0.6, lw=1.2, label=f"{mn}, C1")
        ax.plot(cl.alpha + moff[m], cl.dLogP, color=MCOL[m], ls=(0, (3, 1.5)), lw=0.9, label=f"{mn}, CL")
    ax.set_title(tn, pad=3)
    ax.set_xlabel(r"split rate $\alpha$")
    ax.set_xticks([0.1, 0.25, 0.5, 1.0]); ax.set_xticklabels([".10", ".25", ".50", "1.0"])
axes[0].set_ylabel(r"$\Delta\log p$(gold)")
h, l = axes[0].get_legend_handles_labels()
order = sorted(range(len(l)), key=lambda i: (l[i].endswith("CL"), i))  # C1 entries first, then CL
fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=6, frameon=False,
           handlelength=1.8, columnspacing=1.0, borderaxespad=0.1)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
fig.savefig(f"{OUT}/fig_dose.pdf")
plt.close(fig)
