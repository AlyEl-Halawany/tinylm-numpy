"""Finite-difference checks for each numeric block on its own.

If one of these fails, the model gradient check will fail too, and this tells
you which block to look at.
"""

import numpy as np

from tinylm.ops import (
    causal_mask,
    causal_mean_matrix,
    gelu_backward,
    gelu_forward,
    layernorm_backward,
    layernorm_forward,
    softmax,
    softmax_cross_entropy,
)

EPS = 1e-6


def numeric_grad(f, x, index, eps=EPS):
    original = x[index]
    x[index] = original + eps
    plus = f()
    x[index] = original - eps
    minus = f()
    x[index] = original
    return (plus - minus) / (2 * eps)


def test_softmax_rows_sum_to_one():
    x = np.random.default_rng(0).standard_normal((4, 7))
    p = softmax(x)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p >= 0)


def test_softmax_is_shift_invariant():
    x = np.random.default_rng(0).standard_normal((3, 5))
    assert np.allclose(softmax(x), softmax(x + 100.0))


def test_causal_mask_is_lower_triangular():
    m = causal_mask(5)
    assert m.shape == (5, 5)
    assert m[0].sum() == 1
    assert m[4].sum() == 5
    assert not m[0, 1:].any()


def test_causal_mean_matrix_rows():
    a = causal_mean_matrix(4)
    assert np.allclose(a[0], [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(a[3], [0.25, 0.25, 0.25, 0.25])
    assert np.allclose(a.sum(axis=1), 1.0)


def test_layernorm_forward_normalizes():
    x = np.random.default_rng(1).standard_normal((2, 3, 6)) * 5 + 3
    out, _ = layernorm_forward(x, np.ones(6), np.zeros(6))
    assert np.allclose(out.mean(axis=-1), 0.0, atol=1e-12)
    assert np.allclose(out.var(axis=-1), 1.0, atol=1e-6)


def test_layernorm_backward_matches_finite_differences():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 4, 5))
    gain = rng.standard_normal(5)
    bias = rng.standard_normal(5)
    dout = rng.standard_normal((2, 4, 5))

    def loss():
        out, _ = layernorm_forward(x, gain, bias)
        return float((out * dout).sum())

    out, cache = layernorm_forward(x, gain, bias)
    dx, dgain, dbias = layernorm_backward(dout, cache)

    for idx in [(0, 1, 2), (1, 3, 4), (0, 0, 0)]:
        assert abs(numeric_grad(loss, x, idx) - dx[idx]) < 1e-7
    for i in range(5):
        assert abs(numeric_grad(loss, gain, i) - dgain[i]) < 1e-7
        assert abs(numeric_grad(loss, bias, i) - dbias[i]) < 1e-7


def test_gelu_backward_matches_finite_differences():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3, 4)) * 2
    dout = rng.standard_normal((3, 4))

    def loss():
        out, _ = gelu_forward(x)
        return float((out * dout).sum())

    out, cache = gelu_forward(x)
    dx = gelu_backward(dout, cache)
    for idx in [(0, 0), (1, 2), (2, 3)]:
        assert abs(numeric_grad(loss, x, idx) - dx[idx]) < 1e-7


def test_gelu_is_close_to_relu_for_large_positive_inputs():
    x = np.array([5.0, 8.0])
    out, _ = gelu_forward(x)
    assert np.allclose(out, x, atol=1e-4)


def test_cross_entropy_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    logits = rng.standard_normal((2, 3, 5))
    targets = rng.integers(0, 5, size=(2, 3))

    def loss():
        return softmax_cross_entropy(logits, targets)[0]

    value, dlogits = softmax_cross_entropy(logits, targets)
    for idx in [(0, 0, 1), (1, 2, 4), (0, 1, 0)]:
        assert abs(numeric_grad(loss, logits, idx) - dlogits[idx]) < 1e-7


def test_cross_entropy_of_uniform_logits_is_log_vocab():
    logits = np.zeros((1, 1, 8))
    loss, _ = softmax_cross_entropy(logits, np.zeros((1, 1), dtype=int))
    assert abs(loss - np.log(8)) < 1e-12


def test_cross_entropy_gradient_sums_to_zero():
    rng = np.random.default_rng(5)
    logits = rng.standard_normal((2, 2, 6))
    targets = rng.integers(0, 6, size=(2, 2))
    _, dlogits = softmax_cross_entropy(logits, targets)
    assert np.allclose(dlogits.sum(axis=-1), 0.0, atol=1e-12)
