"""Numeric building blocks, each with a hand-written backward pass.

Every forward function returns a small cache of the values its gradient needs.
Nothing here recomputes activations during the backward pass, and nothing here
calls into a deep learning library.
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def causal_mask(block_size: int) -> np.ndarray:
    """Boolean mask that is True where a position is allowed to look."""
    return np.tril(np.ones((block_size, block_size), dtype=bool))


def causal_mean_matrix(block_size: int) -> np.ndarray:
    """Matrix that replaces attention in the ablation baseline.

    Row t holds 1/(t+1) on every position up to and including t, so the output
    at position t is the running mean of the values up to t. It is causal by
    construction, which keeps the comparison to real attention honest.
    """
    mask = causal_mask(block_size).astype(np.float64)
    return mask / mask.sum(axis=1, keepdims=True)


def layernorm_forward(x, gain, bias, eps=1e-5):
    """Normalize over the last axis, then apply a learned scale and shift."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * inv_std
    out = gain * x_hat + bias
    return out, (x_hat, inv_std, gain)


def layernorm_backward(dout, cache):
    """Gradient of layer normalization.

    The normalization ties every element of a row to every other element, so
    the gradient is not simply dout * gain. Both the mean and the variance
    depend on x, and the two correction terms below are what carries that
    dependency back to the input.
    """
    x_hat, inv_std, gain = cache
    d_x_hat = dout * gain
    n = d_x_hat.shape[-1]
    sum_d = d_x_hat.sum(axis=-1, keepdims=True)
    sum_d_xhat = (d_x_hat * x_hat).sum(axis=-1, keepdims=True)
    dx = (inv_std / n) * (n * d_x_hat - sum_d - x_hat * sum_d_xhat)
    axes = tuple(range(dout.ndim - 1))
    d_gain = (dout * x_hat).sum(axis=axes)
    d_bias = dout.sum(axis=axes)
    return dx, d_gain, d_bias


_GELU_C = np.sqrt(2.0 / np.pi)


def gelu_forward(x):
    """Gaussian error linear unit, tanh approximation."""
    inner = _GELU_C * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    out = 0.5 * x * (1.0 + t)
    return out, (x, t)


def gelu_backward(dout, cache):
    x, t = cache
    inner_grad = _GELU_C * (1.0 + 3 * 0.044715 * x ** 2)
    dout_dx = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * inner_grad
    return dout * dout_dx


def softmax_cross_entropy(logits, targets):
    """Mean cross entropy over every token, plus its gradient.

    logits: (batch, time, vocab), targets: (batch, time) integer ids.
    """
    batch, time, vocab = logits.shape
    shifted = logits - logits.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - logsumexp

    flat_log_probs = log_probs.reshape(-1, vocab)
    flat_targets = targets.reshape(-1)
    rows = np.arange(flat_targets.shape[0])
    n = flat_targets.shape[0]
    loss = -np.mean(flat_log_probs[rows, flat_targets])

    dlogits = np.exp(flat_log_probs)
    dlogits[rows, flat_targets] -= 1.0
    dlogits /= n
    return float(loss), dlogits.reshape(batch, time, vocab)
