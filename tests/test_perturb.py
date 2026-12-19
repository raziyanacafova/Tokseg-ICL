"""Unit tests for the perturbation engine and conditions (proposal W1).

Run:  pytest -q tests
The byte-level BPE tests use the real Llama-3 tokenizer (via the `llama-models` pip
package, offline) and, when HF access is available, Qwen2.5 / Llama-3.1 from the Hub
(set TOKSEG_HF_MODELS="Qwen/Qwen2.5-7B,meta-llama/Llama-3.1-8B").
The SentencePiece path is tested with a small Metaspace+byte-fallback tokenizer
trained on the fly, and with google/gemma-2-2b if listed in TOKSEG_HF_MODELS.
"""
import os
import random

import pytest

from tokseg.adapters import HFAdapter
from tokseg.conditions import build_conditions
from tokseg.perturb import resegment
from tokseg.tasks import TASKS, build_prompt

TEXTS = [
    "a great , moving film",
    "It's an unbelievably well-crafted, heart-warming story — truly 10/10!",
    "Ünïcödé naïve café résumé 東京 データ 🙂 emojis",
    "   leading and   multiple   spaces\tand tabs",
    "numbers 1234567 and symbols #$%^&*()",
]


def _adapters():
    out = []
    try:
        from tokseg.local_tokenizers import llama3_tiktoken, llama3_hf
        out += [llama3_tiktoken(), llama3_hf()]
    except Exception as e:  # pragma: no cover
        print("llama3 local tokenizer unavailable:", e)
    out.append(_toy_sentencepiece())
    for name in filter(None, os.environ.get("TOKSEG_HF_MODELS", "").split(",")):
        from tokseg.adapters import load_hf_adapter
        out.append(load_hf_adapter(name.strip()))
    return out


def _toy_sentencepiece():
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(byte_fallback=True, unk_token="<unk>"))
    tk.normalizer = normalizers.Replace(" ", "▁")
    tk.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=True)
    tk.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    corpus = [t * 3 for t in TEXTS] + ["the movie was great and the plot was thin"] * 50
    byte_toks = [f"<0x{i:02X}>" for i in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=420, special_tokens=["<unk>", "<s>"] + byte_toks,
                                  initial_alphabet=pre_tokenizers.Metaspace().alphabet() if hasattr(pre_tokenizers.Metaspace, "alphabet") else [])
    tk.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", unk_token="<unk>")
    tok.all_special_ids  # noqa
    ad = HFAdapter(tok, name="toy-sentencepiece")
    # byte tokens were registered as special tokens by the trainer; re-allow them as pieces
    for i in range(256):
        tid = tok.convert_tokens_to_ids(f"<0x{i:02X}>")
        ad._i2b[tid] = bytes([i])
        ad._b2i.setdefault(bytes([i]), tid)
    ad.kind = "sentencepiece"
    return ad


ADAPTERS = _adapters()


@pytest.fixture(params=ADAPTERS, ids=lambda a: a.name)
def ad(request):
    return request.param


@pytest.mark.parametrize("text", TEXTS)
def test_offsets_reconstruct(ad, text):
    ids, offs = ad.encode_with_offsets(text)
    raw = text.encode()
    assert b"".join(raw[s:e] for s, e in offs) == raw


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("mode", ["binary", "finest"])
def test_string_preserved(ad, text, alpha, mode):
    ids, offs = ad.encode_with_offsets(text)
    r = resegment(ad, ids, offs, [(0, len(text.encode()))], alpha, seed=7, mode=mode)
    assert ad.ids_bytes(r.ids) == text.encode()
    assert ad.decode(r.ids) == ad.decode(ids)
    assert len(r.ids) == len(ids) + r.n_added
    assert r.n_split == round(alpha * r.n_eligible)
    if alpha == 0.0:
        assert r.ids == list(ids)


def test_nested_across_alpha(ad):
    text = TEXTS[1] * 3
    ids, offs = ad.encode_with_offsets(text)
    span = [(0, len(text.encode()))]
    prev = set()
    for a in [0.1, 0.25, 0.5, 1.0]:
        r = resegment(ad, ids, offs, span, a, seed=11)
        cur = {(x["pos"], tuple(x["piece_ids"])) for x in r.records}
        assert prev <= cur
        prev = cur


def test_deterministic(ad):
    text = TEXTS[1]
    ids, offs = ad.encode_with_offsets(text)
    a = resegment(ad, ids, offs, [(0, len(text.encode()))], 0.5, seed=3)
    b = resegment(ad, ids, offs, [(0, len(text.encode()))], 0.5, seed=3)
    assert a.ids == b.ids


def test_only_spans_touched(ad):
    text = "KEEP THIS PART " + TEXTS[1] + " KEEP THIS TOO"
    ids, offs = ad.encode_with_offsets(text)
    a = len("KEEP THIS PART".encode())
    b = a + len((" " + TEXTS[1]).encode())
    r = resegment(ad, ids, offs, [(a, b)], 1.0, seed=1)
    for rec in r.records:
        s, e = offs[rec["pos"]]
        assert s >= a and e <= b


def test_no_space_split_flag(ad):
    text = " the movie was great and the plot was thin" * 3
    ids, offs = ad.encode_with_offsets(text)
    r = resegment(ad, ids, offs, [(0, len(text.encode()))], 1.0, seed=1, allow_space_split=False)
    assert r.n_space_splits == 0


@pytest.mark.parametrize("task", ["sst2", "ag_news", "antonym"])
def test_conditions(ad, task):
    spec = TASKS[task]
    demos = [("a great , moving film", (spec.verbalizers or [" x"])[0]), (TEXTS[1], (spec.verbalizers or [" y"])[-1])]
    p = build_prompt(spec, demos, "the plot is thin but the acting is superb")
    for filler in ["prefix", "per_demo"]:
        cs = build_conditions(ad, p, [0.1, 0.25, 0.5], ("unit", task), filler=filler)
        by = {(c.cond, c.alpha): c for c in cs}
        c0 = by[("C0", 0.0)].ids
        for a in [0.1, 0.25, 0.5]:
            c1, c2, c3, cl = (by[(k, a)] for k in ("C1", "C2", "C3", "CL"))
            assert len(cl.ids) == len(c1.ids)  # length control is exact
            assert c3.meta["n_added"] == c1.meta["n_added"] + c2.meta["n_added"]
            # query region identical in C0 and C1 (suffix after the last demo)
            n_tail = len(ad.encode_with_offsets(p.text)[0]) - _first_query_tok(ad, p)
            assert c1.ids[-n_tail:] == c0[-n_tail:]
            assert c2.ids[: _first_query_tok(ad, p)] == c0[: _first_query_tok(ad, p)]


def _first_query_tok(ad, p):
    ids, offs = ad.encode_with_offsets(p.text)
    last_demo_end = p.demo_spans[-1][1]
    return next(i for i, (s, e) in enumerate(offs) if s >= last_demo_end)
