"""RQ3: does demo re-segmentation degrade the task representation?

Task vectors follow Hendel et al. (2023): for a prompt of k demonstrations plus a dummy
query x', the residual stream at the final token at layer l is the task vector v_l.
It is evaluated by patching it into a zero-shot prompt "Q: x\\nA:" at the same layer
and position and reading the top-1 next token (first token of the gold answer).

For each test query i we build, from the same demos and dummy query:
  C0        canonical demos                     -> v_can
  C1@alpha  re-segmented demos                  -> v_pert(alpha)
  CL@alpha  canonical + length-matched filler   -> v_len(alpha)
  C0alt     canonical, *different* demo sample  -> noise floor for cosine similarity
and record, for every layer:
  cos(v_can, v_pert), cos(v_can, v_len), cos(v_can, v_can_alt)
  injection accuracy / gold log-prob for each vector source, plus the mean vectors.
Layer l* is chosen on the dev queries with v_can (as in Hendel et al.); the analysis
reports test accuracy at l* and full layer curves.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch

from .conditions import build_conditions
from .perturb import stable_seed
from .tasks import TASKS, build_prompt, filter_len, load_task_data, sample_demos


def run(args, model=None, ad=None):
    from .modeling import get_layers, hidden_at_last, load_model, patch_last_position, score_next_token

    if model is None:
        model, ad = load_model(args.model, dtype=args.dtype, quant=getattr(args, "quant", "none"))
    n_layers = len(get_layers(model))
    layers = list(range(1, n_layers + 1)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for task in args.tasks:
        # resumable per task: a finished task is skipped, a half-finished one is removed and redone
        if os.path.exists(args.out):
            with open(args.out) as fh:
                rows = [l for l in fh if l.strip()]
            mine = [json.loads(l) for l in rows if json.loads(l)["task"] == task]
            if any(r["kind"] == "inject" and r["layer"] == layers[-1] for r in mine):
                print(f"{task}: already complete in {args.out}, skipping")
                continue
            if mine:
                print(f"{task}: removing {len(mine)} rows of an unfinished run")
                with open(args.out, "w") as fh:
                    fh.writelines(l for l in rows if json.loads(l)["task"] != task)
        fout = open(args.out, "a")
        spec = TASKS[task]
        train, test = load_task_data(task, args.data_dir)
        rnd = random.Random(777)
        pool = filter_len(test, spec)
        qs = rnd.sample(pool, min(args.n_dev + args.n_test, len(pool)))
        split = ["dev"] * args.n_dev + ["test"] * (len(qs) - args.n_dev)

        ext_prompts, ext_keys = [], []  # extraction prompts
        zs_ids, gold, icl_ids = [], [], []
        for i, (qx, qy) in enumerate(qs):
            demos = sample_demos(train, spec, args.k, stable_seed(task, i, "demos"), exclude=qx)
            alt = sample_demos(train, spec, args.k, stable_seed(task, i, "alt"), exclude=qx)
            dummy = rnd.choice([d for d in filter_len(train, spec) if d not in demos and d[0] != qx])
            p = build_prompt(spec, demos, dummy[0])
            for c in build_conditions(ad, p, args.alphas, (task, i, "tv"), ("C0", "C1", "CL"), filler=args.filler):
                ext_prompts.append(c.ids)
                ext_keys.append((i, c.cond if c.cond == "C0" else f"{c.cond}@{c.alpha}"))
            ext_prompts.append(ad.encode(build_prompt(spec, alt, dummy[0]).text))
            ext_keys.append((i, "C0alt"))
            zs = build_prompt(spec, [], qx).text
            zs_ids.append(ad.encode(zs))
            icl_ids.append(ad.encode(build_prompt(spec, demos, qx).text))  # same demos, real query
            gold.append(ad.encode(qy)[0])

        H = hidden_at_last(model, ext_prompts, ad.bos_id, max_tokens=args.max_tokens)  # [N, L+1, d]
        vec = {}
        for (i, src), h in zip(ext_keys, H):
            vec.setdefault(src, {})[i] = h
        srcs = sorted(vec)
        n = len(qs)

        # cosine similarities per query and layer
        for src in srcs:
            if src == "C0":
                continue
            for i in range(n):
                cs = torch.nn.functional.cosine_similarity(vec["C0"][i], vec[src][i], dim=-1).tolist()
                fout.write(json.dumps(dict(kind="cos", model=args.model, task=task, qid=i, split=split[i], pair=f"C0~{src}", cos=cs)) + "\n")

        # baselines: zero-shot and full ICL
        for name, seqs in (("zero_shot", zs_ids), ("icl_C0", icl_ids)):
            r = score_next_token(model, seqs, ad.bos_id, gold_ids=gold, max_tokens=args.max_tokens)
            for i in range(n):
                fout.write(json.dumps(dict(kind="baseline", model=args.model, task=task, qid=i, split=split[i], source=name,
                                           correct=int(r[i]["top1"] == gold[i]), logp_gold=r[i]["logp_gold"])) + "\n")

        # mean task vectors from dev prompts
        dev_idx = [i for i in range(n) if split[i] == "dev"]
        means = {f"mean_{s}": torch.stack([vec[s][i] for i in dev_idx]).mean(0) for s in srcs if s != "C0alt"}

        # injection at every layer, for every vector source
        for layer in layers:
            for src in srcs + list(means):
                if src in means:
                    V = means[src][layer].unsqueeze(0).expand(n, -1)
                else:
                    V = torch.stack([vec[src][i][layer] for i in range(n)])
                r = score_next_token(model, zs_ids, ad.bos_id, gold_ids=gold, max_tokens=args.max_tokens,
                                     hook_ctx=patch_last_position(model, layer, V))
                acc = []
                for i in range(n):
                    c = int(r[i]["top1"] == gold[i])
                    acc.append(c)
                    fout.write(json.dumps(dict(kind="inject", model=args.model, task=task, qid=i, split=split[i], layer=layer,
                                               source=src, correct=c, logp_gold=r[i]["logp_gold"])) + "\n")
            fout.flush()
            print(f"{task} layer {layer}: done", flush=True)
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["antonym", "country-capital"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n_dev", type=int, default=50)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.50, 1.0])
    ap.add_argument("--layers", default="all", help="'all' or comma list, e.g. 8,10,12,14,16")
    ap.add_argument("--filler", default="prefix", choices=["prefix", "per_demo"])
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16 on L4/A100; float16 on T4")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"], help="4bit = fits an 8B model on a T4")
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
