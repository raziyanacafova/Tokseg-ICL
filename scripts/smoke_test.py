"""End-to-end CPU smoke test: real Llama-3 tokenizer + tiny *random* Llama model.

Checks that every stage runs and writes well-formed outputs. Accuracies are meaningless
(random weights). Usage:  python scripts/smoke_test.py
"""
import os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from tokseg.local_tokenizers import llama3_hf
from tokseg import behavioral, task_vectors

torch.manual_seed(0)
ad = llama3_hf(); ad.bos_id = 128000
cfg = LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
model = LlamaForCausalLM(cfg).eval()
data = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs("smoke_out", exist_ok=True)
for f in ("smoke_out/behavioral.jsonl", "smoke_out/tv.jsonl"):
    if os.path.exists(f): os.remove(f)
a = behavioral.argparse.Namespace(model="tiny-random-llama", tasks=["sst2", "ag_news", "antonym"], k=[4], seeds=[0, 1],
    n_queries=12, alphas=[0.1, 0.25, 0.5], conditions=["C0", "C1", "C2", "C3", "CL"], mode="binary", no_space_split=False,
    filler="prefix", data_dir=data, dtype="float32", max_tokens=8192, out="smoke_out/behavioral.jsonl")
behavioral.run(a, model, ad)
behavioral.run(a, model, ad)  # resume: must add nothing
t = task_vectors.argparse.Namespace(model="tiny-random-llama", tasks=["antonym"], k=5, n_dev=4, n_test=8, alphas=[0.1, 0.5],
    layers="all", filler="prefix", data_dir=data, dtype="float32", max_tokens=8192, out="smoke_out/tv.jsonl")
task_vectors.run(t, model, ad)
print("rows:", sum(1 for _ in open("smoke_out/behavioral.jsonl")), sum(1 for _ in open("smoke_out/tv.jsonl")))
