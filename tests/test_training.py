"""Optimizer and training step behavior."""

import numpy as np

from tinylm.config import Config
from tinylm.model import Model
from tinylm.optim import Adam, lr_at


def tiny_setup(seed=0, vocab=17, block=8, layers=2, heads=2, d_model=16, dtype="float64"):
    cfg = Config(vocab_size=vocab, block_size=block, n_layer=layers, n_head=heads, d_model=d_model, dtype=dtype)
    model = Model(cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x = rng.integers(0, vocab, size=(4, block))
    y = rng.integers(0, vocab, size=(4, block))
    return model, x, y


def test_a_single_gradient_step_lowers_the_loss():
    model, x, y = tiny_setup()
    before = model.loss(x, y)
    _, grads = model.loss_and_grads(x, y)
    lr = 0.1
    for name, grad in grads.items():
        model.params[name] -= lr * grad
    after = model.loss(x, y)
    assert after < before, f"loss went from {before} to {after}"


def test_adam_training_lowers_the_loss_on_a_fixed_batch():
    model, x, y = tiny_setup()
    optimizer = Adam(model.params)
    losses = []
    for _ in range(30):
        loss, grads = model.loss_and_grads(x, y)
        losses.append(loss)
        optimizer.step(model.params, grads, lr=5e-3)
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.5 * losses[0]


def test_adam_first_step_moves_by_roughly_the_learning_rate():
    params = {"w": np.array([1.0, -2.0, 3.0])}
    grads = {"w": np.array([0.5, -0.5, 2.0])}
    optimizer = Adam(params, eps=0.0)
    optimizer.step(params, grads, lr=0.01)
    # With bias correction, the first step is lr * g / |g|, so every entry
    # moves by exactly the learning rate in the direction against its gradient.
    assert np.allclose(params["w"], np.array([0.99, -1.99, 2.99]))


def test_adam_second_moment_handles_zero_gradients():
    params = {"w": np.array([1.0])}
    optimizer = Adam(params)
    optimizer.step(params, {"w": np.array([0.0])}, lr=0.1)
    assert np.allclose(params["w"], np.array([1.0]))


def test_learning_rate_schedule_shape():
    peak, warmup, total = 1e-3, 10, 100
    assert lr_at(0, peak, warmup, total) < lr_at(5, peak, warmup, total)
    assert abs(lr_at(warmup - 1, peak, warmup, total) - peak) < 1e-12
    assert lr_at(50, peak, warmup, total) < peak
    assert lr_at(total - 1, peak, warmup, total) < lr_at(50, peak, warmup, total)
    assert abs(lr_at(total, peak, warmup, total) - 0.1 * peak) < 1e-12
