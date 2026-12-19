"""String-preserving re-segmentation engine (proposal Section 4.2).

Given the canonical token ids of a full prompt and the byte spans that may be
perturbed (e.g. the demonstration inputs), replace a fraction alpha of the
eligible tokens by a sequence of smaller vocabulary tokens whose bytes concatenate
to exactly the same bytes. The decoded string is therefore identical; only the
segmentation changes.

Design choices (all deterministic given `seed`):
  * Eligible token = regular (non-special) token lying entirely inside a span,
    at least 2 bytes long, with at least one valid split.
  * Nested selection: each eligible token receives a random priority once; the
    tokens split at alpha=0.10 are a subset of those split at 0.25, which are a
    subset of those at 0.50. This makes the dose-response curve paired and much
    less noisy.
  * The split point for each token is drawn once and reused across alphas.
  * n_split = round(alpha * n_eligible) (exact rate, not Bernoulli).
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from .adapters import TokenizerAdapter

Span = Tuple[int, int]


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:15], 16)


@dataclass
class PerturbResult:
    ids: List[int]
    n_tokens_in_spans: int
    n_eligible: int
    n_split: int
    n_added: int
    n_space_splits: int  # splits that only detach a leading space, e.g. " great" -> " " + "great"
    records: List[dict] = field(default_factory=list)


def _valid_splits(adapter: TokenizerAdapter, b: bytes, allow_space_split: bool) -> List[int]:
    out = []
    for i in range(1, len(b)):
        if not allow_space_split and i == 1 and b[:1] == b" ":
            continue
        if adapter.bytes_to_id(b[:i]) is not None and adapter.bytes_to_id(b[i:]) is not None:
            out.append(i)
    return out


def _finest(adapter: TokenizerAdapter, b: bytes) -> List[int]:
    """Split into UTF-8 characters when each is a token, else single bytes."""
    try:
        chars = [c.encode("utf-8") for c in b.decode("utf-8")]
        if all(adapter.bytes_to_id(c) is not None for c in chars):
            return [adapter.bytes_to_id(c) for c in chars]
    except UnicodeDecodeError:
        pass
    ids = [adapter.bytes_to_id(bytes([x])) for x in b]
    if any(i is None for i in ids):
        raise ValueError("No byte-level pieces available for %r" % b)
    return ids


def resegment(
    adapter: TokenizerAdapter,
    ids: Sequence[int],
    offsets: Sequence[Span],
    spans: Sequence[Span],
    alpha: float,
    seed: int,
    mode: str = "binary",
    allow_space_split: bool = True,
) -> PerturbResult:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    rng = random.Random(seed)
    in_span, eligible = [], []
    for pos, (s, e) in enumerate(offsets):
        if any(s >= a and e <= b for a, b in spans) and e > s:
            in_span.append(pos)
            tb = adapter.token_bytes(ids[pos])
            if len(tb) < 2:
                continue
            if mode == "binary":
                vs = _valid_splits(adapter, tb, allow_space_split)
                if not vs:
                    continue
                eligible.append((pos, vs))
            else:
                eligible.append((pos, None))
    # draw priorities and split points for *all* eligible tokens, in order, so they do not depend on alpha
    prio = {pos: rng.random() for pos, _ in eligible}
    point = {pos: (rng.choice(vs) if vs else None) for pos, vs in eligible}
    n_split = int(round(alpha * len(eligible)))
    chosen = set(sorted(prio, key=prio.get)[:n_split])

    new_ids, records, added, space_splits = [], [], 0, 0
    for pos, tid in enumerate(ids):
        if pos not in chosen:
            new_ids.append(tid)
            continue
        tb = adapter.token_bytes(tid)
        if mode == "binary":
            i = point[pos]
            pieces = [adapter.bytes_to_id(tb[:i]), adapter.bytes_to_id(tb[i:])]
            if i == 1 and tb[:1] == b" ":
                space_splits += 1
        elif mode == "finest":
            pieces = _finest(adapter, tb)
        else:
            raise ValueError(mode)
        new_ids.extend(pieces)
        added += len(pieces) - 1
        records.append({"pos": pos, "piece_ids": list(pieces), "orig": tb.decode("utf-8", "replace"), "pieces": [adapter.token_bytes(p).decode("utf-8", "replace") for p in pieces]})

    # Validation assertion (proposal 4.2 step 4): identical bytes and identical decoded string.
    if adapter.ids_bytes(new_ids) != adapter.ids_bytes(list(ids)):
        raise AssertionError("Perturbation changed the underlying bytes")
    return PerturbResult(new_ids, len(in_span), len(eligible), len(chosen), added, space_splits, records)
