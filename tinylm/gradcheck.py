"""Numerical gradient checking.

The hand-written backward pass is the part of this project most likely to be
subtly wrong, and a wrong gradient does not crash: it just trains a worse
model. So the analytic gradients are compared against central finite
differences.

For a scalar loss L and a parameter entry theta:

    dL/dtheta  ~=  (L(theta + eps) - L(theta - eps)) / (2 * eps)

Central differences cancel the first-order error term, which is why the
comparison can be tight. Everything runs in float64, because in float32 the
finite difference is dominated by rounding noise.

Two things make the comparison meaningful:

1. Entries whose true gradient is essentially zero cannot be judged by relative
   error. Dividing a difference of 1e-10 by a gradient of 1e-8 always looks
   bad, even when the gradient is right. So an entry passes if it is close in
   absolute terms, which is the usual allclose rule, and the headline number
   is the worst relative error among entries that carry real signal.
2. The absolute floor is 1e-8. That is the size of the truncation error the
   central difference itself carries at eps = 1e-6, so a tighter floor would
   flag the approximation rather than the gradient: a true gradient of 6e-6
   typically comes back from the finite difference within about 1e-9.
2. Every parameter of the model is checked, not a sample, when the model is
   small enough for it to be cheap.
"""

from __future__ import annotations

import numpy as np


def check_gradients(model, idx, targets, eps=1e-6, max_per_tensor=None, seed=0,
                    atol=1e-8, rtol=1e-6, significant=1e-5):
    """Compare analytic gradients against finite differences.

    max_per_tensor=None checks every entry of every parameter, which is only
    practical for a very small model. Passing an integer checks that many
    random entries per tensor instead.

    Returns per-entry rows and a summary dict.
    """
    if model.params["pos_emb"].dtype != np.float64:
        raise ValueError("gradient checking requires a float64 model")

    loss, grads = model.loss_and_grads(idx, targets)
    rng = np.random.default_rng(seed)
    rows = []

    for name, value in model.params.items():
        flat = value.reshape(-1)
        if not np.shares_memory(flat, value):
            raise RuntimeError(f"parameter {name} is not contiguous")
        analytic = grads[name].reshape(-1)
        size = flat.size
        if max_per_tensor is None or size <= max_per_tensor:
            positions = np.arange(size)
        else:
            positions = rng.choice(size, size=max_per_tensor, replace=False)

        for pos in positions:
            original = float(flat[pos])
            flat[pos] = original + eps
            loss_plus = model.loss(idx, targets)
            flat[pos] = original - eps
            loss_minus = model.loss(idx, targets)
            flat[pos] = original

            numeric = (loss_plus - loss_minus) / (2 * eps)
            exact = float(analytic[pos])
            abs_error = abs(numeric - exact)
            denom = abs(numeric) + abs(exact)
            rows.append(
                {
                    "param": name,
                    "index": int(pos),
                    "analytic": exact,
                    "numeric": float(numeric),
                    "abs_error": abs_error,
                    "rel_error": abs_error / denom if denom > 0 else 0.0,
                    "ok": bool(abs_error <= atol + rtol * abs(numeric)),
                }
            )

    significant_rows = [r for r in rows if abs(r["analytic"]) >= significant]
    worst = max(significant_rows, key=lambda r: r["rel_error"]) if significant_rows else None
    failures = [r for r in rows if not r["ok"]]
    summary = {
        "checked": len(rows),
        "significant": len(significant_rows),
        "failures": len(failures),
        "max_rel_error": worst["rel_error"] if worst else 0.0,
        "worst_param": worst["param"] if worst else "",
        "worst_index": worst["index"] if worst else -1,
        "max_abs_error": max(r["abs_error"] for r in rows),
        "loss": float(loss),
        "passed": len(failures) == 0,
    }
    return rows, summary
