"""RQ1/RQ2 behavioral grid: every (model, task, demo seed, query) under C0/C1/C2/C3/CL x alpha.

Writes one JSON line per scored prompt. Resumable: rows already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

from .conditions import build_conditions
from .tasks import TASKS, build_prompt, filter_len, load_task_data, sample_demos


def label_token_ids(adapter, spec):
    ids = [adapter.encode(v) for v in spec.verbalizers]
    first = [x[0] for x in ids]
    if len(set(first)) != len(first):
        raise ValueError(f"verbalizers share a first token for {adapter.name}: {ids}")
    multi = [v for v, x in zip(spec.verbalizers, ids) if len(x) > 1]
    if multi:
        print(f"[warn] multi-token verbalizers scored by first token only: {multi}")
    return first


def select_queries(test, spec, n, seed=12345):
    pool = filter_len(test, spec)
    rnd = random.Random(seed)
    if spec.is_classification:  # balanced queries
        per = n // len(spec.verbalizers)
        out = []
        for v in spec.verbalizers:
            c = [d for d in pool if d[1] == v]
            out += rnd.sample(c, min(per, len(c)))
        rnd.shuffle(out)
        return out
    return rnd.sample(pool, min(n, len(pool)))


def run(args, model=None, ad=None):
    from .modeling import load_model, score_next_token

    if model is None:
        model, ad = load_model(args.model, dtype=args.dtype, quant=getattr(args, "quant", "none"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            for l in fh:
                r = json.loads(l)
                done.add((r["task"], r["k"], r["seed"], r["qid"]))
    fout = open(args.out, "a")
    for task in args.tasks:
        spec = TASKS[task]
        train, test = load_task_data(task, args.data_dir)
        queries = select_queries(test, spec, args.n_queries)
        lab = label_token_ids(ad, spec) if spec.is_classification else None
        for k in args.k:
            for seed in args.seeds:
                demos = sample_demos(train, spec, k, seed)
                demo_inputs = {d[0] for d in demos}
                todo, meta = [], []
                for qid, (qx, qy) in enumerate(queries):
                    if (task, k, seed, qid) in done or qx in demo_inputs:
                        continue
                    p = build_prompt(spec, demos, qx)
                    conds = build_conditions(ad, p, args.alphas, (task, k, seed, qid), args.conditions,
                                             mode=args.mode, allow_space_split=not args.no_space_split,
                                             filler=args.filler)
                    gold = spec.verbalizers.index(qy) if lab else ad.encode(qy)[0]
                    for c in conds:
                        todo.append(c.ids)
                        meta.append((qid, gold, c))
                if not todo:
                    continue
                t0 = time.time()
                gold_ids = None if lab else [m[1] for m in meta]
                res = score_next_token(model, todo, ad.bos_id, label_ids=lab, gold_ids=gold_ids, max_tokens=args.max_tokens)
                for (qid, gold, c), r in zip(meta, res):
                    row = dict(model=args.model, task=task, k=k, seed=seed, qid=qid, cond=c.cond, alpha=c.alpha, gold=gold, **c.meta)
                    if lab:
                        lp = r["logp_labels"]
                        m = max(lp)
                        z = [math.exp(x - m) for x in lp]
                        s = sum(z)
                        pr = [x / s for x in z]
                        row.update(pred=int(max(range(len(lp)), key=lp.__getitem__)), logp_gold=lp[gold], logp_labels=lp,
                                   p_gold_norm=pr[gold], label_entropy=-sum(p * math.log(p) for p in pr if p > 0),
                                   label_mass=s * math.exp(m))
                    else:
                        row.update(pred=r["top1"], logp_gold=r["logp_gold"])
                    row["correct"] = int(row["pred"] == gold)
                    fout.write(json.dumps(row) + "\n")
                fout.flush()
                print(f"{args.model} {task} k={k} seed={seed}: {len(todo)} prompts in {time.time()-t0:.1f}s", flush=True)
    fout.close()


def make_args(**overrides):
    """Default arguments as a Namespace, with overrides (for use from a notebook)."""
    a = build_parser().parse_args(["--model", overrides.get("model", "x"), "--out", overrides.get("out", "x")])
    for k, v in overrides.items():
        if not hasattr(a, k):
            raise KeyError(f"unknown option {k}")
        setattr(a, k, v)
    return a


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["sst2", "ag_news", "antonym", "country-capital"])
    ap.add_argument("--k", nargs="+", type=int, default=[8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n_queries", type=int, default=500)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.10, 0.25, 0.50, 1.0])
    ap.add_argument("--conditions", nargs="+", default=["C0", "C1", "C2", "C3", "CL"])
    ap.add_argument("--mode", default="binary", choices=["binary", "finest"])
    ap.add_argument("--no_space_split", action="store_true", help="forbid splits that only detach the leading space")
    ap.add_argument("--filler", default="prefix", choices=["prefix", "per_demo"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16 on L4/A100; float16 on T4")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"], help="4bit = fits an 8B model on a T4")
    ap.add_argument("--max_tokens", type=int, default=16384, help="padded tokens per forward batch")
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
