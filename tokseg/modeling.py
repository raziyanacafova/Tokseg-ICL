"""Model loading, batched forward-pass scoring, hidden-state extraction and patching."""
from __future__ import annotations

import contextlib
from typing import List, Optional, Sequence

import torch


def load_model(name: str, dtype: str = "bfloat16", device_map: str = "auto", quant: str = "none", **kw):
    """Load a causal LM (a torch.nn.Module) and its tokenizer adapter.

    quant="4bit" loads the weights in 4-bit NF4 (bitsandbytes) so an 8B model fits on a 16 GB T4.
    Compute still happens in `dtype` (use float16 on T4, which has no bfloat16).
    """
    from transformers import AutoModelForCausalLM
    from .adapters import load_hf_adapter

    torch_dtype = getattr(torch, dtype)
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch_dtype)
    elif quant != "none":
        raise ValueError(quant)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype, device_map=device_map, **kw)
    except TypeError:  # transformers < 4.56 uses torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype, device_map=device_map, **kw)
    model.eval()
    return model, load_hf_adapter(name)


def _device(model):
    return next(model.parameters()).device


def _batches(seqs: Sequence[List[int]], max_tokens: int, max_bs: int = 64):
    """Length-sorted batches under a padded-token budget; yields lists of original indices."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    cur: List[int] = []
    for i in order:
        L = len(seqs[i])
        if cur and (L * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def _pad(seqs, bos, pad_id, device):
    seqs = [([bos] if bos is not None else []) + list(s) for s in seqs]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):  # right padding: positions stay 0..len-1, real tokens never see pads
        ids[j, : len(s)] = torch.tensor(s)
        att[j, : len(s)] = 1
    last = att.sum(1) - 1
    return ids.to(device), att.to(device), last.to(device)


@torch.no_grad()
def score_next_token(model, seqs: Sequence[List[int]], bos: Optional[int], label_ids: Optional[List[int]] = None,
                     gold_ids: Optional[List[int]] = None, max_tokens: int = 16384, hook_ctx=None):
    """For each sequence return the next-token distribution summary at its last position.

    Returns list of dicts with: top1 (id), logp_labels (log-probs over full vocab for label_ids),
    logp_gold (log-prob of gold_ids[i] if given).
    """
    dev = _device(model)
    pad_id = 0
    out: List[dict] = [None] * len(seqs)  # type: ignore
    for idx in _batches(seqs, max_tokens):
        ids, att, last = _pad([seqs[i] for i in idx], bos, pad_id, dev)
        ctx = hook_ctx(idx, last) if hook_ctx else contextlib.nullcontext()
        with ctx:
            lg = _last_logits(model, ids, att, last)
        lp = torch.log_softmax(lg, -1)
        top1 = lp.argmax(-1).tolist()
        for j, i in enumerate(idx):
            d = {"top1": top1[j]}
            if label_ids is not None:
                d["logp_labels"] = lp[j, label_ids].tolist()
            if gold_ids is not None:
                d["logp_gold"] = float(lp[j, gold_ids[i]])
            out[i] = d
    return out


def _last_logits(model, ids, att, last):
    """Logits at each sequence's last real position, without materialising [B, L, vocab]."""
    body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    h = body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    h = h[torch.arange(h.shape[0], device=h.device), last]
    lg = model.get_output_embeddings()(h).float()
    cap = getattr(model.config, "final_logit_softcapping", None)  # Gemma-2
    if cap:
        lg = torch.tanh(lg / cap) * cap
    return lg


def get_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("cannot find decoder layers")


@torch.no_grad()
def hidden_at_last(model, seqs: Sequence[List[int]], bos: Optional[int], max_tokens: int = 16384) -> torch.Tensor:
    """Residual stream at the last position: [n, n_layers+1, d]; index 0 = embeddings, index l = raw
    output of block l-1 (captured by hooks, i.e. *before* the final norm, so it is exactly what
    patch_last_position(model, l, ...) overwrites)."""
    dev = _device(model)
    blocks = get_layers(model)
    res = [None] * len(seqs)
    for idx in _batches(seqs, max_tokens):
        ids, att, last = _pad([seqs[i] for i in idx], bos, 0, dev)
        ar = torch.arange(len(idx), device=dev)
        caught = []

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            caught.append(h[ar, last].float().cpu())

        handles = [b.register_forward_hook(hook) for b in blocks]
        try:
            emb = model.get_input_embeddings()(ids)
            body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
            body(input_ids=ids, attention_mask=att, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        stack = torch.stack([emb[ar, last].float().cpu()] + caught, 1)
        for j, i in enumerate(idx):
            res[i] = stack[j]
    return torch.stack(res)


def patch_last_position(model, layer: int, vectors: torch.Tensor):
    """Context-manager factory: replace hidden_states[layer] (output of block layer-1) at each
    sequence's last real position by vectors[i]. Use as `hook_ctx` in score_next_token."""
    blocks = get_layers(model)

    @contextlib.contextmanager
    def ctx(idx, last):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            v = vectors[idx].to(h.device, h.dtype)
            h[torch.arange(h.shape[0], device=h.device), last] = v
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        handle = blocks[layer - 1].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()
    return ctx
