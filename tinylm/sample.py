"""Sampling from a trained model."""

from __future__ import annotations

import numpy as np

from .ops import softmax


def generate(model, tokenizer, prompt="", n_tokens=200, temperature=1.0, top_k=None, seed=0):
    """Generate text one token at a time.

    The context is truncated to block_size at every step, which is what makes a
    fixed-size positional table enough: the model never sees a sequence longer
    than it was trained on.
    """
    cfg = model.cfg
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt) if prompt else [tokenizer.encode("\n")[0]]
    if not ids:
        ids = [0]

    context = list(ids)
    generated = []
    for _ in range(n_tokens):
        window = np.array([context[-cfg.block_size :]], dtype=np.int32)
        logits, _ = model.forward(window, return_cache=False)
        next_logits = logits[0, -1].astype(np.float64) / max(temperature, 1e-6)

        if top_k is not None and top_k > 0:
            cutoff = np.sort(next_logits)[-top_k]
            next_logits = np.where(next_logits >= cutoff, next_logits, -np.inf)

        probs = softmax(next_logits)
        next_id = int(rng.choice(probs.shape[0], p=probs))
        generated.append(next_id)
        context.append(next_id)

    return tokenizer.decode(generated)
