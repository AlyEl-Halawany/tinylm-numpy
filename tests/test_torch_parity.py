"""The PyTorch model must agree with the hand-written NumPy reference.

This is the test that keeps the two implementations honest. It builds the NumPy
model, copies every parameter into the PyTorch model and compares logits on the
same input. A transposed weight, a missing bias or a different GELU shows up
immediately, which is what lets the faster path be trusted with the training
runs that the reference could never afford.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinylm.config import Config
from tinylm.model import Model
from tinylm.torch_model import GPT


def test_logits_match_the_reference():
    cfg = Config(vocab_size=97, block_size=16, n_layer=2, n_head=2, d_model=16)
    reference = Model(cfg, seed=3)
    candidate = GPT.from_numpy_params(reference.params, cfg)
    idx = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(3, 16)).astype(np.int64)
    expected, _ = reference.forward(idx, return_cache=False)
    with torch.no_grad():
        actual, _, _ = candidate(torch.from_numpy(idx))
    diff = float(np.abs(expected - actual.numpy()).max())
    assert diff < 1e-5, f"max logit difference {diff}"


def test_loss_matches_the_reference():
    from tinylm.ops import softmax_cross_entropy

    cfg = Config(vocab_size=64, block_size=12, n_layer=2, n_head=4, d_model=8)
    reference = Model(cfg, seed=11)
    candidate = GPT.from_numpy_params(reference.params, cfg)
    rng = np.random.default_rng(1)
    x = rng.integers(0, cfg.vocab_size, size=(2, 12)).astype(np.int64)
    y = rng.integers(0, cfg.vocab_size, size=(2, 12)).astype(np.int64)
    logits, _ = reference.forward(x, return_cache=False)
    expected, _ = softmax_cross_entropy(logits, y)
    with torch.no_grad():
        _, actual, _ = candidate(torch.from_numpy(x), torch.from_numpy(y))
    assert abs(expected - float(actual)) < 1e-5
