"""A byte-level BPE tokenizer trained on the corpus.

The NumPy reference model ships with a character tokenizer because a character
vocabulary keeps the from-scratch model small enough to read. At the scale the
PyTorch path trains at, a character vocabulary wastes most of the context
window on spelling, so the training runs use a byte-level BPE tokenizer trained
on the training split of the corpus.

Byte level means the vocabulary always covers every input: the 256 possible
bytes are in it from the start, so any UTF-8 text encodes and decodes back to
itself. Nothing here is allowed to see the validation split.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|endoftext|>"]
DOCUMENT_SEPARATOR = "<|endoftext|>"


def train_bpe(
    paths: list[str | Path],
    vocab_size: int,
    out_path: str | Path,
    seed: int = 0,
) -> Tokenizer:
    """Train a byte-level BPE tokenizer and write it to disk.

    `vocab_size` counts the 256 byte tokens and the special token, so the number
    of learned merges is `vocab_size - 256 - len(SPECIAL_TOKENS)`.
    """
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    # The trainer is deterministic given the input files, so `seed` is accepted
    # for symmetry with the training runs and recorded, not used here.
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train([str(p) for p in paths], trainer)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def n_merges(tokenizer: Tokenizer) -> int:
    return len(tokenizer.get_vocab()) - 256 - len(SPECIAL_TOKENS)


def document_separator_id(tokenizer: Tokenizer) -> int:
    return tokenizer.token_to_id(DOCUMENT_SEPARATOR)
