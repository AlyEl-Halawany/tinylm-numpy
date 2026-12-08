"""The same GPT architecture, in PyTorch, with a key/value cache.

The NumPy model in `tinylm/model.py` stays the reference implementation: it is
small enough to read end to end, its backward pass is written out by hand, and
a finite-difference gradient check covers every parameter. This module exists
for everything that a hand-written implementation cannot do at a useful speed:
training on a real corpus, mixed precision, gradient accumulation, and batched
inference with a cache.

The two implementations are kept structurally identical on purpose. Same
pre-normalization, same GELU tanh approximation, same tied output projection,
same separate q, k and v projections with biases. `tests/test_torch_parity.py`
loads NumPy weights into this model and compares logits, so a change that
breaks one path breaks the test.

Two implementation notes worth defending:

* Attention is written out with matmul, mask and softmax instead of calling the
  fused kernel. The fused kernel is faster, but the cached decode path needs
  exactly the same masking logic as the full path, and having one function serve
  both is what makes the cache testable. `tests/test_kv_cache.py` checks that
  decoding token by token produces the same logits as one full forward pass.
* The cache is a list of (key, value) tensors per layer, shaped
  (batch, head, position, head_dim). It is never copied on read, so decoding is
  linear in the number of new tokens rather than quadratic in the context.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """Shape of the PyTorch model. Mirrors tinylm.config.Config where it can."""

    vocab_size: int = 2048
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0
    tie_weights: bool = True
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def causal_mask(n_query: int, n_key: int, device=None) -> torch.Tensor:
    """Boolean mask, True where a query may attend.

    Queries are the last `n_query` positions of a key axis of length `n_key`,
    which is what decoding with a cache looks like: one query, many keys.
    """
    query_pos = torch.arange(n_query, device=device).unsqueeze(1) + (n_key - n_query)
    key_pos = torch.arange(n_key, device=device).unsqueeze(0)
    return key_pos <= query_pos


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.dropout = cfg.dropout
        self.q = nn.Linear(cfg.d_model, cfg.d_model)
        self.k = nn.Linear(cfg.d_model, cfg.d_model)
        self.v = nn.Linear(cfg.d_model, cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_head, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, cache=None, mask=None):
        b, t, _ = x.shape
        q = self._split(self.q(x))
        k = self._split(self.k(x))
        v = self._split(self.v(x))
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        n_key = k.size(2)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if mask is None:
            mask = causal_mask(t, n_key, device=x.device)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            weights = F.dropout(weights, p=self.dropout)
        y = (weights @ v).transpose(1, 2).reshape(b, t, self.n_head * self.head_dim)
        return self.out(y), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc(x), approximate="tanh")
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout)
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cache=None, mask=None):
        a, new_cache = self.attn(self.ln1(x), cache, mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.lm_head = None if cfg.tie_weights else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Scale the two projections that write into the residual stream, so the
        # residual variance does not grow with depth. Same rule as the NumPy
        # reference and as the GPT-2 paper.
        for name, p in self.named_parameters():
            if name.endswith("out.weight") or name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ shape
    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def n_params_non_embedding(self) -> int:
        n = self.n_params - self.tok_emb.weight.numel() - self.pos_emb.weight.numel()
        return n

    def param_groups(self, weight_decay: float) -> list[dict]:
        """Decay matrices only. Biases and layer-norm gains are not decayed."""
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    # ---------------------------------------------------------------- forward
    def forward(self, idx, targets=None, caches=None, positions=None, mask=None):
        """Run the model on token ids of shape (batch, time).

        `caches` is a list of per-layer (key, value) pairs from a previous call,
        `positions` overrides the position ids (needed when sequences of
        different lengths share a padded batch), and `mask` overrides the causal
        mask with a (batch, time, key) boolean tensor.
        """
        b, t = idx.shape
        past = 0 if caches is None else caches[0][0].size(2)
        if past + t > self.cfg.block_size:
            raise ValueError(
                f"sequence length {past + t} exceeds block_size {self.cfg.block_size}"
            )
        if positions is None:
            positions = torch.arange(past, past + t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, new_cache = block(x, None if caches is None else caches[i], mask)
            new_caches.append(new_cache)
        x = self.ln_f(x)
        if self.lm_head is None:
            logits = x @ self.tok_emb.weight.T
        else:
            logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), targets.view(-1)
            )
        return logits, loss, new_caches

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_cache: bool = True,
        stop_token: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling for a batch of prompts.

        With `use_cache` the prompt is prefilled once and every new token costs
        a single position of attention; without it the whole context is
        recomputed per token, which is the baseline the serving benchmark
        compares against.
        """
        self.eval()
        out = idx
        caches = None
        if use_cache:
            logits, _, caches = self(out)
            next_logits = logits[:, -1, :]
        else:
            next_logits = None
        finished = torch.zeros(out.size(0), dtype=torch.bool, device=out.device)
        for _ in range(max_new_tokens):
            if use_cache:
                logits = next_logits
            else:
                logits, _, _ = self(out)
                logits = logits[:, -1, :]
            next_token = self._sample(logits, temperature, top_k, generator)
            out = torch.cat((out, next_token), dim=1)
            if stop_token is not None:
                finished |= next_token.squeeze(1) == stop_token
                if bool(finished.all()):
                    break
            if use_cache:
                logits_full, _, caches = self(out[:, -1:], caches=caches)
                next_logits = logits_full[:, -1, :]
        return out

    @staticmethod
    def _sample(logits, temperature: float, top_k: int | None, generator) -> torch.Tensor:
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k, dim=-1)
            cutoff = values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator)

    # ------------------------------------------------------------ conversion
    @classmethod
    def from_numpy_params(cls, params: dict, numpy_cfg) -> "GPT":
        """Build a model from the NumPy reference's parameter dictionary.

        NumPy stores weights as (in, out) because the forward pass multiplies on
        the right; torch stores (out, in). Everything else maps one to one.
        """
        cfg = GPTConfig(
            vocab_size=numpy_cfg.vocab_size,
            block_size=numpy_cfg.block_size,
            n_layer=numpy_cfg.n_layer,
            n_head=numpy_cfg.n_head,
            d_model=numpy_cfg.d_model,
            tie_weights=True,
            eps=numpy_cfg.eps,
        )
        model = cls(cfg)
        with torch.no_grad():
            model.tok_emb.weight.copy_(torch.from_numpy(params["tok_emb"]).float())
            model.pos_emb.weight.copy_(torch.from_numpy(params["pos_emb"]).float())
            for i, block in enumerate(model.blocks):
                p = f"blocks.{i}."
                for name, lin in (("Wq", block.attn.q), ("Wk", block.attn.k), ("Wv", block.attn.v), ("Wo", block.attn.out)):
                    lin.weight.copy_(torch.from_numpy(params[p + name]).float().t())
                block.attn.q.bias.copy_(torch.from_numpy(params[p + "bq"]).float())
                block.attn.k.bias.copy_(torch.from_numpy(params[p + "bk"]).float())
                block.attn.v.bias.copy_(torch.from_numpy(params[p + "bv"]).float())
                block.attn.out.bias.copy_(torch.from_numpy(params[p + "bo"]).float())
                block.ln1.weight.copy_(torch.from_numpy(params[p + "ln1_g"]).float())
                block.ln1.bias.copy_(torch.from_numpy(params[p + "ln1_b"]).float())
                block.ln2.weight.copy_(torch.from_numpy(params[p + "ln2_g"]).float())
                block.ln2.bias.copy_(torch.from_numpy(params[p + "ln2_b"]).float())
                block.mlp.fc.weight.copy_(torch.from_numpy(params[p + "W1"]).float().t())
                block.mlp.fc.bias.copy_(torch.from_numpy(params[p + "b1"]).float())
                block.mlp.proj.weight.copy_(torch.from_numpy(params[p + "W2"]).float().t())
                block.mlp.proj.bias.copy_(torch.from_numpy(params[p + "b2"]).float())
            model.ln_f.weight.copy_(torch.from_numpy(params["lnf_g"]).float())
            model.ln_f.bias.copy_(torch.from_numpy(params["lnf_b"]).float())
        return model

    def config_dict(self) -> dict:
        return self.cfg.to_dict()
