"""Builds the five prompt conditions of Table 1 as token-id sequences.

C0  canonical demos, canonical query
C1  re-segmented demo inputs (alpha), canonical query            <- primary
C2  canonical demos, re-segmented query input (alpha)            <- query control
C3  C1's demo perturbation + C2's query perturbation              <- combined
CL  C0 + exactly as many neutral filler tokens as C1 added        <- length control

Template tokens, labels and the answer position are never touched. C1/C2/C3 for a
given (demo seed, query, alpha) share their random draws, so C3 is literally the
union of C1 and C2 and every comparison is paired.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .adapters import TokenizerAdapter
from .perturb import resegment, stable_seed
from .tasks import Prompt

FILLER_TEXT = (
    " The following lines are provided for layout purposes only and carry no information"
    " about the examples or the answer." * 40
)


@dataclass
class CondPrompt:
    cond: str
    alpha: float
    ids: List[int]
    meta: Dict = field(default_factory=dict)


def _filler_ids(adapter: TokenizerAdapter, n: int) -> List[int]:
    ids = adapter.encode(FILLER_TEXT)
    if n > len(ids):
        ids = ids * (n // len(ids) + 1)
    return ids[:n]


def build_conditions(
    adapter: TokenizerAdapter,
    prompt: Prompt,
    alphas: Sequence[float],
    seed_key: tuple,
    conditions: Sequence[str] = ("C0", "C1", "C2", "C3", "CL"),
    mode: str = "binary",
    allow_space_split: bool = True,
    filler: str = "prefix",
) -> List[CondPrompt]:
    ids, offs = adapter.encode_with_offsets(prompt.text)
    canon_bytes = adapter.ids_bytes(ids)
    out = []
    base_meta = {"n_tokens": len(ids)}
    if "C0" in conditions:
        out.append(CondPrompt("C0", 0.0, list(ids), dict(base_meta, n_added=0)))

    # one seed per (seed_key, which-span) -> nested across alphas and shared across C1/C3 and C2/C3
    sd = stable_seed(*seed_key, "demo")
    sq = stable_seed(*seed_key, "query")
    for a in alphas:
        d = resegment(adapter, ids, offs, prompt.demo_spans, a, sd, mode, allow_space_split)
        q = resegment(adapter, ids, offs, [prompt.query_span], a, sq, mode, allow_space_split)
        dmeta = dict(n_eligible=d.n_eligible, n_split=d.n_split, n_added=d.n_added, n_space_splits=d.n_space_splits,
                     n_span_tokens=d.n_tokens_in_spans)
        if "C1" in conditions:
            out.append(CondPrompt("C1", a, d.ids, dict(dmeta, n_tokens=len(d.ids))))
        if "C2" in conditions:
            out.append(CondPrompt("C2", a, q.ids, dict(n_eligible=q.n_eligible, n_split=q.n_split, n_added=q.n_added,
                                                      n_space_splits=q.n_space_splits, n_tokens=len(q.ids))))
        if "C3" in conditions:
            # demo and query spans are disjoint, so C3 = C1 replacements + C2 replacements
            c3 = _merge(ids, d.records, q.records, adapter)
            out.append(CondPrompt("C3", a, c3, dict(n_added=d.n_added + q.n_added, n_tokens=len(c3))))
        if "CL" in conditions:
            if filler == "prefix":
                cl = _filler_ids(adapter, d.n_added) + list(ids)
            elif filler == "per_demo":
                cl = _per_demo_filler(adapter, ids, offs, prompt, d.records)
            else:
                raise ValueError(filler)
            out.append(CondPrompt("CL", a, cl, dict(n_added=d.n_added, n_tokens=len(cl), filler=filler)))

    for c in out:
        if c.cond in ("C1", "C2", "C3"):
            assert adapter.ids_bytes(c.ids) == canon_bytes, f"{c.cond} changed the prompt bytes"
            assert adapter.decode(c.ids) == adapter.decode(ids), f"{c.cond} changed the decoded prompt"
        if c.cond == "CL":
            assert len(c.ids) == len(ids) + c.meta["n_added"]
    return out


def _merge(ids, rec_a, rec_b, adapter):
    repl = {r["pos"]: r["piece_ids"] for r in list(rec_a) + list(rec_b)}
    out = []
    for i, t in enumerate(ids):
        out.extend(repl.get(i, [t]))
    return out


def _per_demo_filler(adapter, ids, offs, prompt, records):
    """Insert, before each demo block, as many filler tokens as that demo gained in C1."""
    per = [0] * len(prompt.demo_spans)
    for r in records:
        s = offs[r["pos"]][0]
        for j, (a, b) in enumerate(prompt.demo_spans):
            if a <= s < b:
                per[j] += len(r["piece_ids"]) - 1
    starts = prompt.block_starts
    out, j = [], 0
    for i, t in enumerate(ids):
        while j < len(starts) and offs[i][0] >= starts[j]:
            out.extend(_filler_ids(adapter, per[j]))
            j += 1
        out.append(t)
    return out
