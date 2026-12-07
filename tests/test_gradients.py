"""The numerical gradient check.

This is the test that separates a real backward pass from a plausible-looking
one. Every parameter entry of a small model is compared against central finite
differences in float64.
"""

import numpy as np
import pytest

from tinylm.config import Config
from tinylm.gradcheck import check_gradients
from tinylm.model import Model


def make_problem(cfg, seed=0, batch=2):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, cfg.vocab_size, size=(batch, cfg.block_size))
    targets = rng.integers(0, cfg.vocab_size, size=(batch, cfg.block_size))
    return idx, targets


def test_every_parameter_matches_finite_differences():
    cfg = Config(vocab_size=13, block_size=8, n_layer=2, n_head=2, d_model=12, dtype="float64")
    model = Model(cfg, seed=1)
    idx, targets = make_problem(cfg)
    _, summary = check_gradients(model, idx, targets, max_per_tensor=None)

    assert summary["checked"] == model.n_params
    assert summary["failures"] == 0
    assert summary["max_rel_error"] < 1e-4


def test_every_parameter_matches_in_the_meanpool_ablation():
    cfg = Config(
        vocab_size=13, block_size=8, n_layer=2, n_head=2, d_model=12, dtype="float64", attention="meanpool"
    )
    model = Model(cfg, seed=2)
    idx, targets = make_problem(cfg)
    _, summary = check_gradients(model, idx, targets, max_per_tensor=None)

    assert summary["failures"] == 0
    assert summary["max_rel_error"] < 1e-4


def test_gradients_are_correct_with_multiple_heads_and_layers():
    cfg = Config(vocab_size=23, block_size=10, n_layer=3, n_head=3, d_model=24, dtype="float64")
    model = Model(cfg, seed=3)
    idx, targets = make_problem(cfg, seed=1)
    _, summary = check_gradients(model, idx, targets, max_per_tensor=6)
    assert summary["failures"] == 0
    assert summary["max_rel_error"] < 1e-4


def test_gradient_check_refuses_float32():
    cfg = Config(vocab_size=13, block_size=6, n_layer=1, n_head=2, d_model=8, dtype="float32")
    model = Model(cfg, seed=4)
    idx, targets = make_problem(cfg)
    with pytest.raises(ValueError):
        check_gradients(model, idx, targets)
