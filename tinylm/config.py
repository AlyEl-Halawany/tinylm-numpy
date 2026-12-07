"""Model and training configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass
class Config:
    """Shape of the model. Everything that changes the parameter count lives here."""

    vocab_size: int
    block_size: int = 64
    n_layer: int = 3
    n_head: int = 4
    d_model: int = 96
    # "causal" is the real model. "meanpool" replaces attention with a causal
    # running mean of the values, which is the ablation baseline.
    attention: str = "causal"
    eps: float = 1e-5
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})"
            )
        if self.attention not in ("causal", "meanpool"):
            raise ValueError(f"unknown attention mode: {self.attention}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        return cls(**data)
