"""Corpus loading and batch sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .tokenizer import CharTokenizer

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "data" / "alice.txt"


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_ids(ids: np.ndarray, val_fraction: float = 0.1):
    """Split the token stream into a training and a validation part.

    The split is a single cut, not a shuffle, so validation text is genuinely
    text the model never saw, and no window straddles the boundary.
    """
    cut = int(len(ids) * (1.0 - val_fraction))
    return ids[:cut], ids[cut:]


def get_batch(ids: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    """Sample a batch of (input, target) pairs.

    Targets are the inputs shifted one position to the left, which is the whole
    training signal for a language model.
    """
    if len(ids) < block_size + 1:
        raise ValueError("corpus is too short for the requested block size")
    starts = rng.integers(0, len(ids) - block_size - 1, size=batch_size)
    x = np.stack([ids[s : s + block_size] for s in starts])
    y = np.stack([ids[s + 1 : s + block_size + 1] for s in starts])
    return x, y


def prepare(corpus_path: str | Path = DEFAULT_CORPUS, val_fraction: float = 0.1):
    """Load the corpus, fit the tokenizer, and return the encoded splits."""
    text = load_corpus(corpus_path)
    tokenizer = CharTokenizer.fit(text)
    ids = np.array(tokenizer.encode(text), dtype=np.int32)
    train_ids, val_ids = split_ids(ids, val_fraction)
    return tokenizer, train_ids, val_ids
