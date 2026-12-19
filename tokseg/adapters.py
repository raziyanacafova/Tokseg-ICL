"""Tokenizer adapters.

Every adapter exposes the same byte-level view of a tokenizer, which is all the
perturbation engine needs:

    encode(text)            -> canonical token ids (no BOS / special tokens)
    token_bytes(id)         -> the exact bytes that token contributes to the text
    bytes_to_id(b)          -> id of a regular vocabulary token whose bytes are b, or None
    decode(ids)             -> text
    bos_id                  -> id to prepend before scoring, or None

Working in bytes (not characters) is what makes the engine correct for byte-level
BPE (Llama-3, Qwen2.5, GPT-2) where single tokens can hold partial UTF-8 characters,
and for SentencePiece models (Gemma, Llama-2, Mistral) where '▁' stands for a
space and '<0xNN>' pieces are byte fallbacks.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, List, Optional


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2 byte <-> unicode table used by every byte-level BPE tokenizer."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_DECODER = {v: k for k, v in _bytes_to_unicode().items()}


class TokenizerAdapter:
    name: str = "base"
    bos_id: Optional[int] = None
    kind: str = "unknown"  # "byte_bpe" | "sentencepiece" | "tiktoken"

    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    def token_bytes(self, tid: int) -> bytes:
        raise NotImplementedError

    def bytes_to_id(self, b: bytes) -> Optional[int]:
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:
        raise NotImplementedError

    def ids_bytes(self, ids: List[int]) -> bytes:
        return b"".join(self.token_bytes(i) for i in ids)

    def encode_with_offsets(self, text: str):
        """Canonical ids + byte offsets (start, end) of each token in text.encode('utf-8')."""
        ids = self.encode(text)
        raw = text.encode("utf-8")
        tb = [self.token_bytes(i) for i in ids]
        joined = b"".join(tb)
        shift = 0
        if joined != raw:
            # SentencePiece "add_dummy_prefix": a leading space is added during encoding.
            if joined == b" " + raw:
                shift = 1
            else:
                raise ValueError("Token bytes do not reconstruct the input text; adapter is wrong for this tokenizer.")
        offs, pos = [], -shift
        for b in tb:
            offs.append((max(pos, 0), pos + len(b)))
            pos += len(b)
        return ids, offs


class TiktokenAdapter(TokenizerAdapter):
    """For local testing with a tiktoken Encoding (e.g. the Llama-3 tokenizer.model)."""

    kind = "tiktoken"

    def __init__(self, enc, name="tiktoken", bos_id=None):
        self.enc = enc
        self.name = name
        self.bos_id = bos_id
        self._special = set(getattr(enc, "_special_tokens", {}).values())
        self._b2i = {}
        for tid in range(enc.n_vocab):
            if tid in self._special:
                continue
            try:
                b = enc.decode_single_token_bytes(tid)
            except KeyError:
                continue
            self._b2i.setdefault(b, tid)

    def encode(self, text):
        return self.enc.encode(text, disallowed_special=())

    @lru_cache(maxsize=None)
    def token_bytes(self, tid):
        return self.enc.decode_single_token_bytes(tid)

    def bytes_to_id(self, b):
        return self._b2i.get(b)

    def decode(self, ids):
        return self.enc.decode(ids)


class HFAdapter(TokenizerAdapter):
    """Wraps a Hugging Face (fast) tokenizer: byte-level BPE or SentencePiece-style."""

    def __init__(self, tok, name=None):
        self.tok = tok
        self.name = name or getattr(tok, "name_or_path", "hf")
        self.bos_id = tok.bos_token_id if self._adds_bos(tok) else None
        self.kind = self._detect_kind(tok)
        self._special = set(tok.all_special_ids)
        added_plain = {}
        try:  # added tokens (chat markers, formatting tokens) are never used as split pieces
            for i, at in tok.added_tokens_decoder.items():
                if getattr(at, "special", True):
                    self._special.add(i)
                else:
                    added_plain[i] = at.content
        except Exception:
            pass
        vocab = tok.get_vocab()
        self._id2tok = {i: t for t, i in vocab.items()}
        self._b2i: Dict[bytes, int] = {}
        self._i2b: Dict[int, bytes] = {}
        for t, i in sorted(vocab.items(), key=lambda kv: kv[1]):
            if i in self._special:
                continue
            b = self._piece_bytes(t)
            if b is None:
                continue
            self._i2b[i] = b
            # prefer a normal piece over a byte-fallback piece with the same bytes
            if i in added_plain:
                continue  # can appear in canonical text, but is not used as a split piece
            if b not in self._b2i or (self.kind == "sentencepiece" and self._id2tok[self._b2i[b]].startswith("<0x")):
                self._b2i[b] = i

    @staticmethod
    def _adds_bos(tok):
        try:
            ids = tok("a", add_special_tokens=True)["input_ids"]
            return tok.bos_token_id is not None and len(ids) > 0 and ids[0] == tok.bos_token_id
        except Exception:
            return False

    @staticmethod
    def _detect_kind(tok):
        try:
            spec = json.loads(tok.backend_tokenizer.to_str())
            s = json.dumps(spec.get("decoder")) + json.dumps(spec.get("pre_tokenizer"))
            if "ByteLevel" in s:
                return "byte_bpe"
            if "Metaspace" in s or "▁" in s or "Replace" in s or "ByteFallback" in s:
                return "sentencepiece"
        except Exception:
            pass
        return "byte_bpe" if "Ġ" in "".join(list(tok.get_vocab())[:5000]) else "sentencepiece"

    def _piece_bytes(self, t: str) -> Optional[bytes]:
        if self.kind == "byte_bpe":
            try:
                return bytes(_BYTE_DECODER[c] for c in t)
            except KeyError:
                return None
        # sentencepiece-style
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
            return bytes([int(t[3:5], 16)])
        return t.replace("▁", " ").encode("utf-8")

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def token_bytes(self, tid):
        try:
            return self._i2b[tid]
        except KeyError:
            raise KeyError(f"token id {tid} ({self._id2tok.get(tid)!r}) is a special token or has no byte form") from None

    def bytes_to_id(self, b):
        return self._b2i.get(b)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def load_hf_adapter(model_name: str, **kw) -> HFAdapter:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, **kw)
    return HFAdapter(tok, name=model_name)
