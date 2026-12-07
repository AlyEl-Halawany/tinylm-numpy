"""The transformer itself: parameter initialization, forward pass, backward pass.

Layout is pre-normalization (normalize, then sublayer, then add the residual
back), the same arrangement GPT-2 uses, because it trains without a warmup
trick and keeps gradients well behaved in a deep stack.

Shape vocabulary used throughout:

    B  batch size
    T  sequence length (block size)
    C  d_model, the width of the residual stream
    H  n_head, the number of attention heads
    D  head dim, C / H
    V  vocabulary size
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .ops import (
    causal_mask,
    causal_mean_matrix,
    gelu_backward,
    gelu_forward,
    layernorm_backward,
    layernorm_forward,
    softmax,
    softmax_cross_entropy,
)


def param_names(cfg: Config) -> list[str]:
    """Ordered list of every parameter name, which fixes the order everywhere."""
    names = ["tok_emb", "pos_emb"]
    for i in range(cfg.n_layer):
        names += [
            f"blocks.{i}.ln1_g",
            f"blocks.{i}.ln1_b",
            f"blocks.{i}.Wq",
            f"blocks.{i}.bq",
            f"blocks.{i}.Wk",
            f"blocks.{i}.bk",
            f"blocks.{i}.Wv",
            f"blocks.{i}.bv",
            f"blocks.{i}.Wo",
            f"blocks.{i}.bo",
            f"blocks.{i}.ln2_g",
            f"blocks.{i}.ln2_b",
            f"blocks.{i}.W1",
            f"blocks.{i}.b1",
            f"blocks.{i}.W2",
            f"blocks.{i}.b2",
        ]
    names += ["lnf_g", "lnf_b"]
    return names


def init_params(cfg: Config, seed: int = 0, dtype=None) -> dict:
    """Initialize every parameter.

    Weights are drawn from a normal distribution with a small standard
    deviation. The two projections that write into the residual stream (the
    attention output projection and the second feed-forward layer) are scaled
    down by 1/sqrt(2 * n_layer) so that the residual stream does not grow with
    depth. Layer normalization gains start at one, every bias at zero.
    """
    dt = np.dtype(dtype) if dtype is not None else np.dtype(cfg.dtype)
    rng = np.random.default_rng(seed)
    C, V, T = cfg.d_model, cfg.vocab_size, cfg.block_size
    std = 0.02
    res_std = std / np.sqrt(2 * cfg.n_layer)

    def normal(*shape, scale=std):
        return (rng.standard_normal(shape) * scale).astype(dt)

    def zeros(*shape):
        return np.zeros(shape, dtype=dt)

    params = {"tok_emb": normal(V, C), "pos_emb": normal(T, C)}
    for i in range(cfg.n_layer):
        p = f"blocks.{i}."
        params[p + "ln1_g"] = np.ones(C, dtype=dt)
        params[p + "ln1_b"] = zeros(C)
        params[p + "Wq"] = normal(C, C)
        params[p + "bq"] = zeros(C)
        params[p + "Wk"] = normal(C, C)
        params[p + "bk"] = zeros(C)
        params[p + "Wv"] = normal(C, C)
        params[p + "bv"] = zeros(C)
        params[p + "Wo"] = normal(C, C, scale=res_std)
        params[p + "bo"] = zeros(C)
        params[p + "ln2_g"] = np.ones(C, dtype=dt)
        params[p + "ln2_b"] = zeros(C)
        params[p + "W1"] = normal(C, 4 * C)
        params[p + "b1"] = zeros(4 * C)
        params[p + "W2"] = normal(4 * C, C, scale=res_std)
        params[p + "b2"] = zeros(C)
    params["lnf_g"] = np.ones(C, dtype=dt)
    params["lnf_b"] = zeros(C)
    return params


def num_params(params: dict) -> int:
    return int(sum(v.size for v in params.values()))


def _split_heads(x, cfg: Config):
    """(B, T, C) -> (B, H, T, D)."""
    B, T, C = x.shape
    return x.reshape(B, T, cfg.n_head, cfg.head_dim).transpose(0, 2, 1, 3)


def _merge_heads(x, cfg: Config):
    """(B, H, T, D) -> (B, T, C)."""
    B, H, T, D = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * D)


class Model:
    """Wraps the parameter dictionary with a forward and a backward pass."""

    def __init__(self, cfg: Config, params: dict | None = None, seed: int = 0):
        self.cfg = cfg
        self.params = params if params is not None else init_params(cfg, seed=seed)
        self._mask_cache: dict[int, np.ndarray] = {}
        self._mean_cache: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ shapes
    @property
    def n_params(self) -> int:
        return num_params(self.params)

    def mask(self, T: int) -> np.ndarray:
        if T not in self._mask_cache:
            self._mask_cache[T] = causal_mask(T)
        return self._mask_cache[T]

    def mean_matrix(self, T: int) -> np.ndarray:
        if T not in self._mean_cache:
            self._mean_cache[T] = causal_mean_matrix(T).astype(self.params["pos_emb"].dtype)
        return self._mean_cache[T]

    # ----------------------------------------------------------------- forward
    def forward(self, idx: np.ndarray, return_cache: bool = True):
        """Run the model on integer token ids of shape (B, T).

        Returns logits of shape (B, T, V) and, if requested, the cache the
        backward pass needs.
        """
        cfg = self.cfg
        p = self.params
        B, T = idx.shape
        if T > cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {cfg.block_size}")

        C = cfg.d_model
        scale = 1.0 / np.sqrt(cfg.head_dim)
        x = p["tok_emb"][idx] + p["pos_emb"][:T]
        blocks = []

        for i in range(cfg.n_layer):
            pre = f"blocks.{i}."
            x_in = x

            # ---- attention sublayer -------------------------------------
            h, ln1_cache = layernorm_forward(x, p[pre + "ln1_g"], p[pre + "ln1_b"], cfg.eps)
            h_flat = h.reshape(B * T, C)

            if cfg.attention == "causal":
                q = _split_heads((h_flat @ p[pre + "Wq"] + p[pre + "bq"]).reshape(B, T, C), cfg)
                k = _split_heads((h_flat @ p[pre + "Wk"] + p[pre + "bk"]).reshape(B, T, C), cfg)
                v = _split_heads((h_flat @ p[pre + "Wv"] + p[pre + "bv"]).reshape(B, T, C), cfg)
                scores = (q @ k.transpose(0, 1, 3, 2)) * scale
                scores = np.where(self.mask(T), scores, -np.inf)
                attn = softmax(scores, axis=-1)
                y = attn @ v
                attn_cache = {"q": q, "k": k, "v": v, "attn": attn}
            else:
                # Ablation: no query, no key, no softmax. The output at each
                # position is a running mean of the value vectors.
                v = _split_heads((h_flat @ p[pre + "Wv"] + p[pre + "bv"]).reshape(B, T, C), cfg)
                attn = self.mean_matrix(T)
                y = np.einsum("ts,bhsd->bhtd", attn, v)
                attn_cache = {"v": v, "attn": attn}

            y_flat = _merge_heads(y, cfg).reshape(B * T, C)
            attn_out = (y_flat @ p[pre + "Wo"] + p[pre + "bo"]).reshape(B, T, C)
            x = x_in + attn_out

            # ---- feed-forward sublayer ----------------------------------
            x_mid = x
            m, ln2_cache = layernorm_forward(x, p[pre + "ln2_g"], p[pre + "ln2_b"], cfg.eps)
            m_flat = m.reshape(B * T, C)
            f_pre = (m_flat @ p[pre + "W1"] + p[pre + "b1"]).reshape(B, T, 4 * C)
            f_act, gelu_cache = gelu_forward(f_pre)
            ff_flat = f_act.reshape(B * T, 4 * C)
            ff_out = (ff_flat @ p[pre + "W2"] + p[pre + "b2"]).reshape(B, T, C)
            x = x_mid + ff_out

            blocks.append(
                {
                    "x_in": x_in,
                    "h_flat": h_flat,
                    "ln1_cache": ln1_cache,
                    "attn_cache": attn_cache,
                    "y_flat": y_flat,
                    "x_mid": x_mid,
                    "m_flat": m_flat,
                    "ln2_cache": ln2_cache,
                    "f_act": f_act,
                    "gelu_cache": gelu_cache,
                    "ff_flat": ff_flat,
                }
            )

        xf, lnf_cache = layernorm_forward(x, p["lnf_g"], p["lnf_b"], cfg.eps)
        # Weight tying: the output projection reuses the token embedding matrix.
        logits = xf @ p["tok_emb"].T

        if not return_cache:
            return logits, None

        cache = {
            "idx": idx,
            "T": T,
            "B": B,
            "blocks": blocks,
            "lnf_cache": lnf_cache,
            "xf": xf,
        }
        return logits, cache

    # ---------------------------------------------------------------- backward
    def backward(self, cache: dict, dlogits: np.ndarray) -> dict:
        """Backpropagate dLoss/dlogits through every layer.

        Returns a dictionary with the same keys as the parameter dictionary.
        """
        cfg = self.cfg
        p = self.params
        B, T = cache["B"], cache["T"]
        C = cfg.d_model
        scale = 1.0 / np.sqrt(cfg.head_dim)
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        # ---- output projection, with the weight tying folded in ----------
        xf = cache["xf"]
        grads["tok_emb"] += np.einsum("btv,btc->vc", dlogits, xf)
        dx, grads["lnf_g"], grads["lnf_b"] = layernorm_backward(dlogits @ p["tok_emb"], cache["lnf_cache"])

        for i in reversed(range(cfg.n_layer)):
            pre = f"blocks.{i}."
            b = cache["blocks"][i]

            # ---- feed-forward sublayer --------------------------------
            ff_flat = b["ff_flat"]
            grads[pre + "W2"] = ff_flat.T @ dx.reshape(B * T, C)
            grads[pre + "b2"] = dx.reshape(B * T, C).sum(axis=0)
            d_f_act = (dx.reshape(B * T, C) @ p[pre + "W2"].T).reshape(B, T, 4 * C)
            d_f_pre = gelu_backward(d_f_act, b["gelu_cache"])
            d_f_pre_flat = d_f_pre.reshape(B * T, 4 * C)
            grads[pre + "W1"] = b["m_flat"].T @ d_f_pre_flat
            grads[pre + "b1"] = d_f_pre_flat.sum(axis=0)
            d_m = (d_f_pre_flat @ p[pre + "W1"].T).reshape(B, T, C)
            d_ln2, grads[pre + "ln2_g"], grads[pre + "ln2_b"] = layernorm_backward(d_m, b["ln2_cache"])
            dx = dx + d_ln2

            # ---- attention sublayer -----------------------------------
            d_attn_out = dx.reshape(B * T, C)
            grads[pre + "Wo"] = b["y_flat"].T @ d_attn_out
            grads[pre + "bo"] = d_attn_out.sum(axis=0)
            dy = _split_heads((d_attn_out @ p[pre + "Wo"].T).reshape(B, T, C), cfg)

            ac = b["attn_cache"]
            v = ac["v"]
            attn = ac["attn"]
            # y = attn @ v, so d_v[t] = sum_s attn[s, t] * dy[s]
            if cfg.attention == "causal":
                d_v = np.einsum("bhst,bhsd->bhtd", attn, dy)
            else:
                d_v = np.einsum("st,bhsd->bhtd", attn, dy)
            d_v_flat = _merge_heads(d_v, cfg).reshape(B * T, C)
            grads[pre + "Wv"] = b["h_flat"].T @ d_v_flat
            grads[pre + "bv"] = d_v_flat.sum(axis=0)

            if cfg.attention == "causal":
                q, k = ac["q"], ac["k"]
                d_attn = dy @ v.transpose(0, 1, 3, 2)
                # Softmax backward. The masked entries are exactly zero in the
                # forward pass, so they stay zero here without extra work.
                d_scores = attn * (d_attn - (d_attn * attn).sum(axis=-1, keepdims=True))
                d_scores = d_scores * scale
                d_q = d_scores @ k
                d_k = d_scores.transpose(0, 1, 3, 2) @ q
                d_q_flat = _merge_heads(d_q, cfg).reshape(B * T, C)
                d_k_flat = _merge_heads(d_k, cfg).reshape(B * T, C)
                grads[pre + "Wq"] = b["h_flat"].T @ d_q_flat
                grads[pre + "bq"] = d_q_flat.sum(axis=0)
                grads[pre + "Wk"] = b["h_flat"].T @ d_k_flat
                grads[pre + "bk"] = d_k_flat.sum(axis=0)
                d_h = (
                    d_q_flat @ p[pre + "Wq"].T
                    + d_k_flat @ p[pre + "Wk"].T
                    + d_v_flat @ p[pre + "Wv"].T
                )
            else:
                # The mean matrix is a constant, so it has no gradient of its
                # own. Only the value projection learns in this branch.
                d_h = d_v_flat @ p[pre + "Wv"].T

            d_ln1, grads[pre + "ln1_g"], grads[pre + "ln1_b"] = layernorm_backward(
                d_h.reshape(B, T, C), b["ln1_cache"]
            )
            dx = dx + d_ln1

        # ---- embeddings ----------------------------------------------
        idx = cache["idx"]
        np.add.at(grads["tok_emb"], idx.reshape(-1), dx.reshape(B * T, C))
        grads["pos_emb"][:T] += dx.sum(axis=0)
        return grads

    # ------------------------------------------------------------------ loss
    def loss(self, idx: np.ndarray, targets: np.ndarray) -> float:
        """Cross entropy only. Used by the finite-difference gradient check."""
        logits, _ = self.forward(idx, return_cache=False)
        loss, _ = softmax_cross_entropy(logits, targets)
        return loss

    def loss_and_grads(self, idx: np.ndarray, targets: np.ndarray):
        """Cross entropy loss and gradients in one call."""
        logits, cache = self.forward(idx)
        loss, dlogits = softmax_cross_entropy(logits, targets)
        grads = self.backward(cache, dlogits)
        return loss, grads

    def __call__(self, idx):
        return self.forward(idx, return_cache=False)[0]
