"""Decoding with a cache must equal decoding without one."""

import pytest

torch = pytest.importorskip("torch")

from tinylm.torch_model import GPT, GPTConfig


def build(block_size=64, n_layer=3, n_head=4, d_model=64, vocab=128):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab, block_size=block_size, n_layer=n_layer, n_head=n_head, d_model=d_model)).eval()


def test_incremental_forward_matches_full_forward():
    model = build()
    x = torch.randint(0, 128, (2, 9))
    with torch.no_grad():
        full, _, _ = model(x)
        head, _, cache = model(x[:, :5])
        pieces = [head]
        for i in range(5, 9):
            logits, _, cache = model(x[:, i : i + 1], caches=cache)
            pieces.append(logits)
        incremental = torch.cat(pieces, dim=1)
    assert torch.allclose(full, incremental, atol=1e-5)


def test_greedy_generation_matches_without_cache():
    model = build()
    prompt = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        cached = model.generate(prompt, 12, temperature=0.0, use_cache=True)
        plain = model.generate(prompt, 12, temperature=0.0, use_cache=False)
    assert torch.equal(cached, plain)


def test_cache_rejects_context_past_block_size():
    model = build(block_size=8)
    prompt = torch.randint(0, 128, (1, 8))
    with pytest.raises(ValueError):
        model.generate(prompt, 4, temperature=0.0, use_cache=True)
