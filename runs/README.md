# Raw outputs

One JSON line per scored prompt. Every statistic in the paper can be recomputed from these files with `tokseg/analysis.py`.

| File | Produced by | Rows per model |
|---|---|---|
| `baseline_<model>.jsonl` | notebook 02 | C0 only, k = 0 / 4 / 8, 100 queries |
| `behavioral_<model>.jsonl` | notebook 03, section 1 | 48,960 (4 tasks × 3 seeds × queries × 17 prompts) |
| `ablation_nospace_<model>.jsonl` | notebook 03, section 3 | C0, C1, CL without space-only splits, SST-2 and AG-News |
| `taskvec_<model>.jsonl` | notebook 04 | cosine, baseline and injection rows per query and layer |

Main fields: `model, task, k, seed, qid, cond, alpha, n_tokens, n_added, gold, pred, correct, logp_gold`; classification rows also hold `logp_labels`, `label_entropy` and `label_mass`.
