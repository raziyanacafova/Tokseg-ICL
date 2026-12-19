"""Statistical analysis for RQ1-RQ3 (proposal W5). Produces CSV tables, figures and report.md.

Inference unit = query (qid). Every condition is paired with C0 on the same (demo seed, query);
seeds are averaged within query and queries are bootstrap-resampled (cluster bootstrap).

  H1  dose-response: GEE logistic  correct ~ alpha  (C0 as alpha=0, C1 at each alpha), clusters = qid
      plus paired ΔAcc / ΔlogP(gold) vs C0 at every alpha.
  H2  C1 vs CL at each alpha (same number of added tokens): paired difference, one-sided.
  H3  cos(v_can, v_pert) vs the noise floor cos(v_can, v_can_alt); injection accuracy at l*.
  Null-result protocol (Risk 1): equivalence (TOST) if the 90% CI of ΔAcc lies inside ±margin.
  Holm correction across the confirmatory family (H1 slopes + H2 contrasts).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

COND_COLORS = {"C0": "#257de0", "C1": "#f47230", "C2": "#00b894", "C3": "#f2a600", "CL": "#ee7fac"}
COND_MARKERS = {"C0": "o", "C1": "s", "C2": "^", "C3": "D", "CL": "v"}
COND_NAMES = {"C0": "C0 canonical", "C1": "C1 demo re-seg", "C2": "C2 query re-seg", "C3": "C3 both", "CL": "CL length ctrl"}


def read_jsonl(patterns):
    rows = []
    for p in patterns:
        for f in sorted(glob.glob(p)):
            with open(f) as fh:
                rows += [json.loads(l) for l in fh if l.strip()]
    return pd.DataFrame(rows)


def cluster_boot(diff_by_q: np.ndarray, B=5000, seed=0, ci=0.95):
    rng = np.random.default_rng(seed)
    n = len(diff_by_q)
    idx = rng.integers(0, n, (B, n))
    bs = diff_by_q[idx].mean(1)
    lo, hi = np.quantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return float(diff_by_q.mean()), float(lo), float(hi), float(p), bs


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def behavioral_tables(df, margin, B):
    keys = ["model", "task", "k"]
    perturb_stats, summary, h2, h1 = [], [], [], []
    for key, g in df.groupby(keys):
        base = g[g.cond == "C0"].set_index(["seed", "qid"])
        for (cond, alpha), h in g.groupby(["cond", "alpha"]):
            h = h.set_index(["seed", "qid"])
            common = base.index.intersection(h.index)
            b, x = base.loc[common], h.loc[common]
            rec = dict(zip(keys, key), cond=cond, alpha=alpha, n_pairs=len(common), n_queries=common.get_level_values(1).nunique(),
                       acc=x.correct.mean(), acc_C0=b.correct.mean())
            if "label_entropy" in x:
                rec["entropy"] = x.label_entropy.mean()
            if cond != "C0":
                dq = (b.correct - x.correct).groupby(level=1).mean().values  # ΔAcc = Acc_C0 − Acc_cond (proposal 4.3)
                d, lo, hi, p, bs = cluster_boot(dq, B)
                lo90, hi90 = np.quantile(bs, [0.05, 0.95])
                dl = (b.logp_gold - x.logp_gold).groupby(level=1).mean().values  # positive = gold label less likely
                dlm, dllo, dlhi, dlp, _ = cluster_boot(dl, B, seed=1)
                pm, n01, n10 = mcnemar(b.correct.values, x.correct.values)
                rec.update(dAcc=d, dAcc_lo=lo, dAcc_hi=hi, dAcc_p_boot=p, mcnemar_p=pm, n_C0_only=n01, n_cond_only=n10,
                           flip_rate=float((x.pred.values != b.pred.values).mean()),
                           dLogP=dlm, dLogP_lo=dllo, dLogP_hi=dlhi, dLogP_p=dlp,
                           equivalent_within_margin=bool(lo90 > -margin and hi90 < margin))
            summary.append(rec)
            if cond in ("C1", "C2", "C3"):
                perturb_stats.append(dict(zip(keys, key), cond=cond, alpha=alpha, tokens_C0=b.n_tokens.mean(),
                                          tokens=x.n_tokens.mean(), added=x.n_added.mean(),
                                          pct_len_increase=100 * (x.n_tokens / b.n_tokens - 1).mean(),
                                          eligible=x.get("n_eligible", pd.Series(dtype=float)).mean(),
                                          split=x.get("n_split", pd.Series(dtype=float)).mean(),
                                          space_split_frac=(x.get("n_space_splits", 0) / x.get("n_split", 1).replace(0, np.nan)).mean()
                                          if "n_space_splits" in x else np.nan))
        # H2: C1 vs CL
        for alpha in sorted(g.alpha.unique()):
            c1 = g[(g.cond == "C1") & (g.alpha == alpha)].set_index(["seed", "qid"])
            cl = g[(g.cond == "CL") & (g.alpha == alpha)].set_index(["seed", "qid"])
            if c1.empty or cl.empty:
                continue
            common = c1.index.intersection(cl.index)
            dq = (c1.loc[common].correct - cl.loc[common].correct).groupby(level=1).mean().values
            d, lo, hi, p, bs = cluster_boot(dq, B, seed=2)
            dl = (c1.loc[common].logp_gold - cl.loc[common].logp_gold).groupby(level=1).mean().values
            dlm, dllo, dlhi, _, bsl = cluster_boot(dl, B, seed=3)
            h2.append(dict(zip(keys, key), alpha=alpha, acc_C1_minus_CL=d, lo=lo, hi=hi,
                           p_one_sided=float((bs >= 0).mean()), dLogP_C1_minus_CL=dlm, dLogP_lo=dllo, dLogP_hi=dlhi,
                           p_one_sided_logp=float((bsl >= 0).mean())))
        # H1: dose-response
        sub = g[g.cond.isin(["C0", "C1"])].copy()
        sub.loc[sub.cond == "C0", "alpha"] = 0.0
        h1.append(dict(zip(keys, key), **_dose(sub)))
    return pd.DataFrame(perturb_stats), pd.DataFrame(summary), pd.DataFrame(h1), pd.DataFrame(h2)


def _dose(sub):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    out = {}
    try:
        if sub.correct.nunique() > 1:
            m = smf.gee("correct ~ alpha", groups="qid", data=sub, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable()).fit()
            out.update(slope_logit=m.params["alpha"], slope_logit_lo=m.conf_int().loc["alpha", 0],
                       slope_logit_hi=m.conf_int().loc["alpha", 1], p_slope_one_sided=m.pvalues["alpha"] / 2 if m.params["alpha"] < 0 else 1 - m.pvalues["alpha"] / 2)
        ml = smf.ols("logp_gold ~ alpha", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub.qid})
        out.update(slope_logp=ml.params["alpha"], slope_logp_lo=ml.conf_int().loc["alpha", 0], slope_logp_hi=ml.conf_int().loc["alpha", 1],
                   p_slope_logp=ml.pvalues["alpha"])
    except Exception as e:  # degenerate data (e.g. smoke tests)
        out["error"] = str(e)[:120]
    return out


def tv_tables(tv, B):
    cos = tv[tv.kind == "cos"]
    inj = tv[tv.kind == "inject"]
    base = tv[tv.kind == "baseline"]
    rows_cos, rows_inj, best = [], [], {}
    for (model, task), g in inj.groupby(["model", "task"]):
        dev = g[(g.split == "dev") & (g.source == "C0")].groupby("layer").correct.mean()
        L = int(dev.idxmax())
        best[(model, task)] = L
        t = g[(g.split == "test") & (g.layer == L)]
        ref = t[t.source == "C0"].set_index("qid")
        for src, h in t.groupby("source"):
            h = h.set_index("qid").loc[ref.index]
            rec = dict(model=model, task=task, layer=L, source=src, acc=h.correct.mean(), n=len(h))
            if src != "C0":
                d, lo, hi, p, _ = cluster_boot((h.correct - ref.correct).values, B)
                rec.update(dAcc_vs_C0=d, lo=lo, hi=hi, p=p)
            rows_inj.append(rec)
        for src, h in base[(base.model == model) & (base.task == task) & (base.split == "test")].groupby("source"):
            rows_inj.append(dict(model=model, task=task, layer=None, source=src, acc=h.correct.mean(), n=len(h)))
    for (model, task, pair), g in cos.groupby(["model", "task", "pair"]):
        M = np.array(g.cos.tolist())
        L = best.get((model, task))
        for l in range(M.shape[1]):
            rows_cos.append(dict(model=model, task=task, pair=pair, layer=l, cos=M[:, l].mean(), cos_sd=M[:, l].std(), is_best_layer=(l == L)))
    return pd.DataFrame(rows_cos), pd.DataFrame(rows_inj), best


def tv_cos_tests(tv, best, B):
    """At l*: is cos(C0, C1@a) lower than the noise floor cos(C0, C0alt)? and lower than cos(C0, CL@a)?"""
    cos = tv[tv.kind == "cos"]
    out = []
    for (model, task), g in cos.groupby(["model", "task"]):
        L = best.get((model, task))
        if L is None:
            continue
        val = {p: h.set_index("qid").cos.map(lambda c: c[L]) for p, h in g.groupby("pair")}
        for p in val:
            if not p.startswith("C0~C1@"):
                continue
            a = p.split("@")[1]
            for ref in ("C0~C0alt", f"C0~CL@{a}"):
                if ref in val:
                    q = val[p].index.intersection(val[ref].index)
                    d, lo, hi, pv, _ = cluster_boot((val[p].loc[q] - val[ref].loc[q]).values, B)
                    out.append(dict(model=model, task=task, layer=L, pair=p, vs=ref, mean=val[p].loc[q].mean(),
                                    ref_mean=val[ref].loc[q].mean(), diff=d, lo=lo, hi=hi, p=pv))
    return pd.DataFrame(out)


def figures(summary, cos_df, inj_df_full, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "font.size": 9, "lines.linewidth": 2})
    paths = []
    s = summary.copy()
    for (model, k), g in s.groupby(["model", "k"]):
        tasks = sorted(g.task.unique())
        fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.0), squeeze=False)
        for ax, task in zip(axes[0], tasks):
            h = g[g.task == task]
            c0 = h[h.cond == "C0"].acc.mean()
            for cond in ["C0", "C1", "C2", "C3", "CL"]:
                if cond == "C0":
                    ax.axhline(c0, color=COND_COLORS["C0"], lw=2, label=COND_NAMES["C0"])
                    continue
                r = h[h.cond == cond].sort_values("alpha")
                if r.empty:
                    continue
                off = {"C1": -0.012, "C2": -0.004, "C3": 0.004, "CL": 0.012}[cond]  # dodge overlapping markers
                ax.errorbar(r.alpha + off, r.acc, yerr=[(r.acc - (r.acc_C0 - r.dAcc_hi)).clip(lower=0), ((r.acc_C0 - r.dAcc_lo) - r.acc).clip(lower=0)],
                            color=COND_COLORS[cond], marker=COND_MARKERS[cond], ms=6, capsize=2, label=COND_NAMES[cond])
            ax.set_title(task)
            ax.set_xlabel("split rate α")
            ax.set_xticks(sorted(h.alpha.unique()[h.alpha.unique() > 0]))
        axes[0][0].set_ylabel("accuracy")
        hd, lb = axes[0][0].get_legend_handles_labels()
        fig.legend(hd, lb, frameon=False, fontsize=8, loc="lower center", ncol=5)
        fig.suptitle(f"{model} (k={k}) — accuracy by condition; bars = 95% paired-bootstrap CI", fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        p = os.path.join(outdir, f"fig_accuracy_{model.replace('/', '_')}_k{k}.png")
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)
    if cos_df is not None and len(cos_df):
        for (model, task), g in cos_df.groupby(["model", "task"]):
            fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
            pairs = sorted(g.pair.unique())
            c1 = [p for p in pairs if "C1@" in p]
            seq = ["#f9b48c", "#f47230", "#c4561d", "#8a3a12"]  # one-hue (orange) ordinal ramp for alpha
            for j, p in enumerate(c1):
                r = g[g.pair == p]
                axes[0].plot(r.layer, r.cos, color=seq[min(j, 3)], label=p.replace("C0~", "can vs "))
            for p, col, ls in (("C0~C0alt", "#7a7a7a", "--"),):
                r = g[g.pair == p]
                axes[0].plot(r.layer, r.cos, color=col, ls=ls, label="noise floor (other demos)")
            for ax in axes:
                ax.xaxis.get_major_locator().set_params(integer=True)
            axes[0].set_xlabel("layer"); axes[0].set_ylabel("cosine similarity"); axes[0].set_title("task-vector similarity")
            axes[0].legend(frameon=False, fontsize=7)
            inj = inj_df_full[(inj_df_full.model == model) & (inj_df_full.task == task) & (inj_df_full.split == "test")]
            srcs = ["C0"] + sorted(s for s in inj.source.unique() if s.startswith("C1@"))
            for j, src in enumerate(srcs):
                r = inj[inj.source == src].groupby("layer").correct.mean()
                axes[1].plot(r.index, r.values, color=COND_COLORS["C0"] if src == "C0" else seq[min(j - 1, 3)],
                             label="v_can" if src == "C0" else f"v_pert {src}")
            axes[1].set_xlabel("layer"); axes[1].set_ylabel("accuracy (vector injected)"); axes[1].set_title("task-vector injection")
            axes[1].legend(frameon=False, fontsize=7)
            fig.suptitle(f"{model} — {task}", fontsize=9)
            fig.tight_layout()
            p = os.path.join(outdir, f"fig_taskvec_{model.replace('/', '_')}_{task}.png")
            fig.savefig(p, dpi=200)
            plt.close(fig)
            paths.append(p)
    return paths


def md_table(df, cols=None, floatfmt=3):
    if df is None or not len(df):
        return "_(no data)_\n"
    d = df[cols] if cols else df
    d = d.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in d.values)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--behavioral", nargs="*", default=[])
    ap.add_argument("--task_vectors", nargs="*", default=[])
    ap.add_argument("--out", default="results")
    ap.add_argument("--margin", type=float, default=0.02, help="equivalence margin for |ΔAcc| (TOST via 90%% CI)")
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    report = ["# Results: tokenization sensitivity of few-shot demonstrations\n"]
    summary = None
    if a.behavioral:
        df = read_jsonl(a.behavioral)
        ps, summary, h1, h2 = behavioral_tables(df, a.margin, a.boot)
        fam = []
        if "p_slope_one_sided" in h1:
            fam += [("H1", i, p) for i, p in h1.p_slope_one_sided.items() if pd.notna(p)]
        fam += [("H2", i, p) for i, p in h2.p_one_sided.items()] if len(h2) else []
        if fam:
            adj = holm([f[2] for f in fam])
            for (h, i, _), pa in zip(fam, adj):
                (h1 if h == "H1" else h2).loc[i, "p_holm"] = pa
        for name, t in (("perturbation_stats", ps), ("behavioral_summary", summary), ("h1_dose_response", h1), ("h2_c1_vs_cl", h2)):
            t.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        report += ["\n## Perturbation statistics (what the manipulation actually did)\n", md_table(ps),
                   f"\n## Behavioral summary (dAcc = Acc_C0 − Acc_cond, positive = degradation; dLogP = logP_C0(gold) − logP_cond(gold); equivalence margin ±{a.margin})\n",
                   md_table(summary, [c for c in ["model", "task", "k", "cond", "alpha", "n_queries", "acc", "dAcc", "dAcc_lo", "dAcc_hi",
                                                  "mcnemar_p", "flip_rate", "dLogP", "dLogP_lo", "dLogP_hi", "entropy",
                                                  "equivalent_within_margin"] if c in summary]),
                   "\n## H1 — dose-response (C0 as α=0 and C1), cluster-robust\n", md_table(h1),
                   "\n## H2 — C1 vs length-matched filler CL (negative = re-segmentation hurts more than length)\n", md_table(h2)]
    cos_df = inj_full = None
    if a.task_vectors:
        tv = read_jsonl(a.task_vectors)
        cos_df, inj, best = tv_tables(tv, a.boot)
        ct = tv_cos_tests(tv, best, a.boot)
        inj_full = tv[tv.kind == "inject"]
        cos_df.to_csv(os.path.join(a.out, "tv_cosine_by_layer.csv"), index=False)
        inj.to_csv(os.path.join(a.out, "tv_injection_at_best_layer.csv"), index=False)
        ct.to_csv(os.path.join(a.out, "h3_cosine_tests.csv"), index=False)
        report += ["\n## H3 — task-vector injection at dev-selected layer l*\n", md_table(inj),
                   "\n## H3 — cosine at l*: perturbed vs noise floor / length control\n", md_table(ct)]
    figs = figures(summary if summary is not None else pd.DataFrame(columns=["model", "k"]), cos_df, inj_full, a.out)
    report += ["\n## Figures\n"] + [f"![]({os.path.basename(p)})\n" for p in figs]
    with open(os.path.join(a.out, "report.md"), "w") as fh:
        fh.write("\n".join(report))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
