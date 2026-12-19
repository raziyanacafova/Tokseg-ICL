"""Merge result files of one model that were written in parts, and remove duplicate rows.

Why this exists: the Gemma-2-9B behavioral grid was run from two Colab accounts that shared
one Google Drive folder. Google Drive allows two files with the same name, so the results
ended up split over two files. They were renamed to gemma_part1.jsonl / gemma_part2.jsonl
and merged with this script (no duplicate rows were found: 48,960 rows before and after).

Usage:
    python scripts/merge_runs.py --parts runs/gemma_part*.jsonl \
        --model google/gemma-2-9b --out runs/behavioral_google_gemma-2-9b.jsonl
"""
import argparse
import glob
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--parts", nargs="+", required=True)
ap.add_argument("--model", required=True, help="model name written into every row")
ap.add_argument("--out", required=True)
a = ap.parse_args()

parts = sorted(p for pat in a.parts for p in glob.glob(pat))
rows = []
for p in parts:
    with open(p) as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print("skipped a broken line in", p)
df = pd.DataFrame(rows)
df["model"] = a.model
n = len(df)
df = df.drop_duplicates(subset=["task", "k", "seed", "qid", "cond", "alpha"], keep="first")
print(f"parts: {parts}\nrows: {n} -> {len(df)} after removing duplicates")
print(df.groupby(["task", "seed"]).size())
if os.path.exists(a.out):
    raise SystemExit(f"{a.out} already exists; not overwriting")
with open(a.out, "w") as fh:
    for r in df.to_dict("records"):
        fh.write(json.dumps(r) + "\n")
print("written:", a.out)
