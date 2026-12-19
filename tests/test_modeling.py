"""Checks batching/padding and activation patching on a tiny random Llama."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from tokseg.modeling import hidden_at_last, patch_last_position, score_next_token


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2)
    return LlamaForCausalLM(cfg).eval()


def _seqs():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(2, 500, (n,), generator=g).tolist() for n in (3, 17, 9, 30, 1)]


def test_batched_equals_single(model):
    seqs = _seqs()
    batched = score_next_token(model, seqs, bos=1, label_ids=[5, 6, 7], max_tokens=10_000)
    for s, b in zip(seqs, batched):
        with torch.no_grad():
            ref = torch.log_softmax(model(torch.tensor([[1] + s])).logits[0, -1].float(), -1)
        assert b["top1"] == int(ref.argmax())
        assert torch.allclose(torch.tensor(b["logp_labels"]), ref[[5, 6, 7]], atol=1e-4)


def test_hidden_matches_and_patch_identity(model):
    seqs = _seqs()
    H = hidden_at_last(model, seqs, bos=1)
    for s, h in zip(seqs, H):
        with torch.no_grad():
            ref = model(torch.tensor([[1] + s]), output_hidden_states=True).hidden_states
        for l in range(len(ref) - 1):  # last HF hidden state is post-norm; ours is pre-norm by design
            assert torch.allclose(h[l], ref[l][0, -1].float(), atol=1e-4)
    base = score_next_token(model, seqs, 1, label_ids=list(range(500)))
    for layer in (1, 2, 3):
        same = score_next_token(model, seqs, 1, label_ids=list(range(500)), hook_ctx=patch_last_position(model, layer, H[:, layer]))
        for a, b in zip(base, same):
            assert torch.allclose(torch.tensor(a["logp_labels"]), torch.tensor(b["logp_labels"]), atol=1e-4)
    other = score_next_token(model, seqs, 1, label_ids=list(range(500)), hook_ctx=patch_last_position(model, 2, H.flip(0)[:, 2]))
    assert any(not torch.allclose(torch.tensor(a["logp_labels"]), torch.tensor(b["logp_labels"]), atol=1e-3) for a, b in zip(base, other))
