"""The causal property, tested from the outside.

A causal language model may not let position t see position t+1. These tests
prove it by changing the future and watching the past stay put.
"""

import numpy as np

from tinylm.config import Config
from tinylm.model import Model


def tiny_model(**kwargs):
    cfg = Config(vocab_size=17, block_size=8, n_layer=2, n_head=2, d_model=16, dtype="float64", **kwargs)
    return Model(cfg, seed=3)


def test_future_tokens_do_not_change_past_logits():
    model = tiny_model()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 17, size=(1, 8))
    changed = idx.copy()
    changed[0, 4:] = (changed[0, 4:] + 5) % 17

    logits_a, _ = model.forward(idx, return_cache=False)
    logits_b, _ = model.forward(changed, return_cache=False)

    # Positions 0 to 3 only ever looked at tokens 0 to 3, so they must match.
    assert np.allclose(logits_a[0, :4], logits_b[0, :4])
    # The change must actually reach the later positions, otherwise the test
    # above would pass on a broken model that ignores its input.
    assert not np.allclose(logits_a[0, 4:], logits_b[0, 4:])


def test_attention_weights_are_zero_above_the_diagonal():
    model = tiny_model()
    idx = np.random.default_rng(1).integers(0, 17, size=(2, 8))
    _, cache = model.forward(idx)
    for block in cache["blocks"]:
        attn = block["attn_cache"]["attn"]
        assert np.all(attn[..., np.triu_indices(8, k=1)[0], np.triu_indices(8, k=1)[1]] == 0.0)
        assert np.allclose(attn.sum(axis=-1), 1.0)


def test_first_position_attention_is_a_single_look_at_itself():
    model = tiny_model()
    idx = np.random.default_rng(2).integers(0, 17, size=(1, 6))
    _, cache = model.forward(idx)
    for block in cache["blocks"]:
        attn = block["attn_cache"]["attn"]
        assert np.allclose(attn[:, :, 0, 0], 1.0)
        assert np.allclose(attn[:, :, 0, 1:], 0.0)


def test_logits_shape_and_finite_values():
    model = tiny_model()
    idx = np.random.default_rng(4).integers(0, 17, size=(3, 8))
    logits, _ = model.forward(idx, return_cache=False)
    assert logits.shape == (3, 8, 17)
    assert np.all(np.isfinite(logits))


def test_sequence_longer_than_block_size_is_rejected():
    model = tiny_model()
    idx = np.zeros((1, 9), dtype=int)
    try:
        model.forward(idx, return_cache=False)
    except ValueError as exc:
        assert "block_size" in str(exc)
    else:
        raise AssertionError("expected a ValueError")
