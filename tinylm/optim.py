"""Adam, plus the learning rate schedule used for training."""

from __future__ import annotations

import numpy as np


class Adam:
    """Adam with bias correction.

    update, for each parameter entry:

        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g^2
        m_hat = m / (1 - b1^t)
        v_hat = v / (1 - b2^t)
        theta = theta - lr * m_hat / (sqrt(v_hat) + eps)

    The bias correction matters for the first few steps, when m and v are
    initialized at zero and would otherwise be far too small.
    """

    def __init__(self, params: dict, betas=(0.9, 0.99), eps=1e-8):
        self.betas = betas
        self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float) -> None:
        b1, b2 = self.betas
        self.t += 1
        bias1 = 1.0 - b1 ** self.t
        bias2 = 1.0 - b2 ** self.t
        for name, grad in grads.items():
            m = self.m[name]
            v = self.v[name]
            m *= b1
            m += (1.0 - b1) * grad
            v *= b2
            v += (1.0 - b2) * grad * grad
            m_hat = m / bias1
            v_hat = v / bias2
            params[name] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self) -> dict:
        return {"m": self.m, "v": self.v, "t": self.t, "betas": self.betas, "eps": self.eps}

    def load_state_dict(self, state: dict) -> None:
        """Restore a state written by save_checkpoint, or by state_dict."""
        self.m = {k: np.array(v, copy=True) for k, v in state["m"].items()}
        self.v = {k: np.array(v, copy=True) for k, v in state["v"].items()}
        self.t = int(state["t"])


def lr_at(step: int, peak_lr: float, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup, then cosine decay to a floor.

    Warmup exists because Adam's second moment estimate is unreliable for the
    first few steps; taking large steps on a bad estimate can push the model
    into a region it never recovers from. The cosine tail lets the model settle
    instead of bouncing around the minimum at a constant step size.
    """
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return peak_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
