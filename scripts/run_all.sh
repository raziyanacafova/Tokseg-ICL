#!/usr/bin/env bash
# Command-line version of notebooks 01-05 with the settings of the paper (no Colab needed). Run on one GPU with >= 24 GB (L4, A10G, A100, H100).
# The paper used one T4 with 4-bit weights:  DTYPE=float16 QUANT=4bit bash scripts/run_all.sh
#
#   export HF_TOKEN=...            # Llama-3.1 and Gemma are gated: accept the licences on huggingface.co first
#   bash scripts/run_all.sh                    # everything
#   MODELS="Qwen/Qwen2.5-7B" bash scripts/run_all.sh   # one model
#
# Every stage is resumable: re-running skips finished (task, k, seed, query) units.
set -euo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"meta-llama/Llama-3.1-8B Qwen/Qwen2.5-7B google/gemma-2-9b"}
DTYPE=${DTYPE:-bfloat16}
QUANT=${QUANT:-none}
NQ=${NQ:-300}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-runs}
mkdir -p "$OUT"

echo "== W1: unit tests and tokenizer pre-study"
TOKSEG_HF_MODELS=$(echo $MODELS | tr ' ' ',') python -m pytest -q tests
python scripts/perturbation_stats.py --tokenizer $MODELS --k 8 --seeds $SEEDS --n_queries "$NQ" --out "$OUT/perturbation_prestudy.csv"

for M in $MODELS; do
  TAG=$(echo "$M" | tr '/' '_')
  echo "== W2-W3: behavioral grid (C0, C1, C2, C3, CL) for $M"
  python -m tokseg.behavioral --model "$M" --dtype "$DTYPE" --quant "$QUANT" \
      --tasks sst2 ag_news antonym country-capital --k 8 --seeds $SEEDS --n_queries "$NQ" \
      --alphas 0.10 0.25 0.50 1.0 --out "$OUT/behavioral_${TAG}.jsonl"
  echo "== ablation: no space-only splits (C1 + CL only)"
  python -m tokseg.behavioral --model "$M" --dtype "$DTYPE" --quant "$QUANT" \
      --tasks sst2 ag_news --k 8 --seeds $SEEDS --n_queries "$NQ" --conditions C0 C1 CL \
      --alphas 0.10 0.25 0.50 1.0 --no_space_split --out "$OUT/ablation_nospace_${TAG}.jsonl"
  echo "== W4: task vectors for $M"
  python -m tokseg.task_vectors --model "$M" --dtype "$DTYPE" --quant "$QUANT" \
      --tasks antonym country-capital --k 5 --n_dev 50 --n_test 200 --alphas 0.25 0.50 1.0 \
      --out "$OUT/taskvec_${TAG}.jsonl"
done

echo "== W5: statistics"
python -m tokseg.analysis --behavioral "$OUT"/behavioral_*.jsonl --task_vectors "$OUT"/taskvec_*.jsonl --out results/main
python -m tokseg.analysis --behavioral "$OUT"/ablation_nospace_*.jsonl --out results/ablation_nospace
echo "done -> results/main/report.md"
