"""Offline tokenizers for testing without Hugging Face access.

`llama3_tiktoken()` uses the official Llama-3 tokenizer.model shipped in Meta's
`llama-models` pip package (identical BPE ranks/regex to meta-llama/Llama-3.1-8B).
`llama3_hf()` converts the same file into a Hugging Face fast tokenizer so the
HFAdapter code path can be exercised offline.
"""
from pathlib import Path

LLAMA3_PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def _model_path():
    import llama_models
    return Path(llama_models.__file__).parent / "llama3" / "tokenizer.model"


def llama3_tiktoken():
    from llama_models.llama3.tokenizer import Tokenizer
    from .adapters import TiktokenAdapter
    t = Tokenizer(_model_path())
    return TiktokenAdapter(t.model, name="llama3-tiktoken", bos_id=t.bos_id)


def llama3_hf():
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import TikTokenConverter
    from .adapters import HFAdapter
    specials = ["<|begin_of_text|>", "<|end_of_text|>"] + [f"<|reserved_special_token_{i}|>" for i in range(254)]
    tk = TikTokenConverter(vocab_file=str(_model_path()), pattern=LLAMA3_PAT, additional_special_tokens=specials).converted()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>")
    return HFAdapter(tok, name="llama3-hf-local")
