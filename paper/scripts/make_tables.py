import pandas as pd, numpy as np, json
from statsmodels.stats.multitest import multipletests
"""LaTeX table rows of the paper (Tables II-V), built from results/ and runs/.

Usage (from the repository root):  python paper/scripts/make_tables.py
The rows are written to paper/tables/*.tex and are pasted into paper/main.tex.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
R = os.path.join(ROOT, "results", "main"); OUT = os.path.join(HERE, "..", "tables")
os.makedirs(OUT, exist_ok=True)
M=[("meta-llama/Llama-3.1-8B","Llama-3.1-8B"),("Qwen/Qwen2.5-7B","Qwen2.5-7B"),("google/gemma-2-9b","Gemma-2-9B")]
T=[("sst2","SST-2"),("ag_news","AG-News"),("antonym","Antonym"),("country-capital","Capital")]
# --- baseline table
RUNS = os.path.join(ROOT, "runs")
s=pd.read_csv(f"{R}/behavioral_summary.csv")
lines=[]
for m,mn in M:
    b=pd.read_json(os.path.join(RUNS, "baseline_" + m.replace("/", "_") + ".jsonl"), lines=True); g=b.groupby(['task','k']).correct.mean()
    c0=s[(s.model==m)&(s.cond=='C0')].set_index('task').acc
    cells=[f"{100*g[(t,0)]:.0f} / {100*g[(t,8)]:.0f} / {100*c0[t]:.1f}" for t,_ in T]
    lines.append(f"{mn} & "+" & ".join(cells)+r" \\")
open(f"{OUT}/baseline.tex","w").write("\n".join(lines)+"\n")
# --- perturbation stats (avg over models from prestudy)
p=pd.read_csv(os.path.join(ROOT, "results", "perturbation_prestudy.csv"))
lines=[]
for t,tn in T:
    c1=p[(p.task==t)&(p.cond=='C1')]; c2=p[(p.task==t)&(p.cond=='C2')]
    f=lambda d,col,a: d[d.alpha==a][col]
    c0=f(c1,'prompt_tokens_C0',0.5); el=f(c1,'eligible',0.5); q=f(c2,'eligible',0.5)
    l5=f(c1,'pct_length_increase',0.5); l1=f(c1,'pct_length_increase',1.0)
    sp=c1.share_space_only_splits
    rng=lambda x,fmt: f"{fmt.format(x.min())}--{fmt.format(x.max())}" if fmt.format(x.min())!=fmt.format(x.max()) else fmt.format(x.min())
    lines.append(f"{tn} & {rng(c0,'{:.0f}')} & {rng(el,'{:.0f}')} & {rng(q,'{:.1f}')} & {rng(l5,'{:.0f}')} & {rng(l1,'{:.0f}')} & {rng(100*sp.groupby(c1.tokenizer).mean(),'{:.0f}')}"+r" \\")
open(f"{OUT}/perturb.tex","w").write("\n".join(lines)+"\n")
# --- main alpha=1 table with holm-significant McNemar marks (Holm within each condition over 48 cells)
for c in ['C1','C2','C3','CL']:
    x=s[s.cond==c]; s.loc[x.index,'holm']=multipletests(x.mcnemar_p,method='holm')[0]
a=s[s.alpha==1.0]
lines=[]
for m,mn in M:
    for i,(t,tn) in enumerate(T):
        r=a[(a.model==m)&(a.task==t)].set_index('cond')
        def cell(c):
            v=100*r.loc[c,'dAcc']; v=0.0 if abs(v)<0.05 else v
            st=f"{v:+.1f}" if v!=0 else "0.0"
            return (r"\textbf{"+st+r"}$^\dagger$") if r.loc[c,'holm'] else st
        lp=lambda c: f"{r.loc[c,'dLogP']:+.3f}"
        first=(r"\multirow{4}{*}{"+mn+"}") if i==0 else ""
        lines.append(f"{first} & {tn} & {cell('C1')} & {cell('C2')} & {cell('C3')} & {cell('CL')} & {lp('C1')} & {lp('C2')} & {lp('CL')}"+r" \\")
    lines.append(r"\midrule")
open(f"{OUT}/alpha1.tex","w").write("\n".join(lines[:-1])+"\n")
# --- task vector table antonym
tv=pd.read_csv(f"{R}/tv_injection_at_best_layer.csv"); ct=pd.read_csv(f"{R}/h3_cosine_tests.csv")
cosl=pd.read_csv(f"{R}/tv_cosine_by_layer.csv")
lines=[]
for m,mn in M:
    d=tv[(tv.model==m)&(tv.task=='antonym')].set_index('source')
    L=int(d.loc['C0','layer'])
    acc=lambda k: f"{100*d.loc[k,'acc']:.1f}"
    cc=cosl[(cosl.model==m)&(cosl.task=='antonym')&(cosl.layer==L)].set_index('pair').cos
    lines.append(f"{mn} & {L} & {acc('zero_shot')} & {acc('icl_C0')} & {acc('C0')} & {acc('C1@0.5')} & {acc('C1@1.0')} & {acc('C0alt')} & {cc['C0~C1@1.0']:.3f} & {cc['C0~CL@1.0']:.3f} & {cc['C0~C0alt']:.3f}"+r" \\")
open(f"{OUT}/tv.tex","w").write("\n".join(lines)+"\n")
print('tables written to', os.path.abspath(OUT))

# --- share of changed predictions (flip rate, %) at alpha = 1.0: rows = tasks, column groups = models
lines = []
for t, tn in T:
    cells = []
    for m, mn in M:
        r = s[(s.model == m) & (s.task == t) & (s.alpha == 1.0)].set_index("cond").flip_rate * 100
        cells += [f"{r['C1']:.1f}", f"{r['CL']:.1f}", f"{r['C2']:.1f}"]
    lines.append(f"{tn} & " + " & ".join(cells) + r" \\")
open(f"{OUT}/flip.tex", "w").write("\n".join(lines) + "\n")

# --- ablation: C1 at alpha = 1.0 with and without space-only splits
n = pd.read_csv(os.path.join(ROOT, "results", "ablation_nospace", "behavioral_summary.csv"))
lines = []
for m, mn in M:
    for t, tn in T[:2]:
        a_ = s[(s.model == m) & (s.task == t) & (s.cond == "C1") & (s.alpha == 1.0)].iloc[0]
        b_ = n[(n.model == m) & (n.task == t) & (n.cond == "C1") & (n.alpha == 1.0)].iloc[0]
        fa = lambda v: f"{100*v:+.1f}" if abs(100 * v) >= 0.05 else "0.0"
        lines.append(f"{mn} & {tn} & {fa(a_.dAcc)} & {fa(b_.dAcc)} & {a_.dLogP:+.3f} & {b_.dLogP:+.3f}" + r" \\")
open(f"{OUT}/ablation.tex", "w").write("\n".join(lines) + "\n")
