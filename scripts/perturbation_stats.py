"""Tokenizer-only pre-study (no model needed): what does re-segmentation do to the actual prompts?

python scripts/perturbation_stats.py --tokenizer meta-llama/Llama-3.1-8B Qwen/Qwen2.5-7B --out results/perturbation_prestudy.csv
python scripts/perturbation_stats.py --tokenizer local-llama3 --data_dir data      # offline
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from tokseg.tasks import TASKS, build_prompt, load_task_data, sample_demos
from tokseg.behavioral import select_queries
from tokseg.conditions import build_conditions

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", nargs="+", default=["local-llama3"])
ap.add_argument("--tasks", nargs="+", default=["sst2", "ag_news", "antonym", "country-capital"])
ap.add_argument("--k", type=int, nargs="+", default=[8])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--n_queries", type=int, default=500)
ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
ap.add_argument("--data_dir", default=None)
ap.add_argument("--out", default="results/perturbation_prestudy.csv")
a = ap.parse_args()
rows = []
for tk in a.tokenizer:
    if tk == "local-llama3":
        from tokseg.local_tokenizers import llama3_tiktoken; ad = llama3_tiktoken()
    else:
        from tokseg.adapters import load_hf_adapter; ad = load_hf_adapter(tk)
    for task in a.tasks:
        spec = TASKS[task]; tr, te = load_task_data(task, a.data_dir)
        qs = select_queries(te, spec, a.n_queries)
        for k in a.k:
            for seed in a.seeds:
                demos = sample_demos(tr, spec, k, seed)
                for qid, (qx, _) in enumerate(qs):
                    p = build_prompt(spec, demos, qx)
                    for c in build_conditions(ad, p, a.alphas, (task, k, seed, qid), ("C0", "C1", "C2")):
                        rows.append(dict(tokenizer=ad.name, task=task, k=k, seed=seed, qid=qid, cond=c.cond, alpha=c.alpha, **c.meta))
df = pd.DataFrame(rows)
c0 = df[df.cond == "C0"].set_index(["tokenizer", "task", "k", "seed", "qid"]).n_tokens
x = df[df.cond != "C0"].copy()
x["base"] = c0.loc[list(zip(x.tokenizer, x.task, x.k, x.seed, x.qid))].values
x["pct_len"] = 100 * (x.n_tokens / x.base - 1)
x["zero_split"] = x.n_split == 0
x["space_frac"] = x.n_space_splits / x.n_split.where(x.n_split > 0)
g = x.groupby(["tokenizer", "task", "k", "cond", "alpha"]).agg(
    prompt_tokens_C0=("base", "mean"), span_tokens=("n_span_tokens", "mean"), eligible=("n_eligible", "mean"),
    tokens_split=("n_split", "mean"), tokens_added=("n_added", "mean"), pct_length_increase=("pct_len", "mean"),
    share_prompts_with_no_split=("zero_split", "mean"), share_space_only_splits=("space_frac", "mean")).reset_index()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
g.to_csv(a.out, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(g.round(3).to_string(index=False))
