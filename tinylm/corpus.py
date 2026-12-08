"""Corpus preparation: TinyStories text in, token ids out.

TinyStories (Eldan and Li, 2023, arXiv:2305.07759) is a corpus of short
synthetic stories written with a small vocabulary. It is released under the
CDLA-Sharing-1.0 license. Two plain text files are published with it,
`TinyStories-train.txt` and `TinyStories-valid.txt`, and the paper trains on
the first and validates on the second. This module keeps that split: the
tokenizer and the training stream come from the train file only, and every
number reported as validation comes from the valid file.

Both files hold one story per line, with a `<|endoftext|>` line between
stories. Only the first N stories of each file are used, because a CPU run
cannot consume more, and the exact counts are written into the run metadata so
the report can state what was actually seen.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bpe import DOCUMENT_SEPARATOR, load_tokenizer, train_bpe

TRAIN_FILE = "TinyStories-train.txt"
VALID_FILE = "TinyStories-valid.txt"
META_FILE = "corpus_meta.json"


def read_stories(path: str | Path, limit: int | None = None) -> list[str]:
    """Read the first `limit` stories, streaming the file line by line.

    A story can span several lines, so lines are accumulated until the
    separator line closes one. Stopping early matters: the train file is 1.9 GB
    and reading it into memory would cost more RAM than this project has.
    """
    stories: list[str] = []
    buffer: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line == DOCUMENT_SEPARATOR:
                if buffer:
                    stories.append(" ".join(buffer))
                    buffer = []
                    if limit is not None and len(stories) >= limit:
                        break
                continue
            buffer.append(line)
    if buffer and (limit is None or len(stories) < limit):
        stories.append(" ".join(buffer))
    return stories[:limit] if limit is not None else stories


def write_stories(stories: list[str], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for story in stories:
            f.write(story + "\n" + DOCUMENT_SEPARATOR + "\n")


def encode_stories(tokenizer, stories: list[str], chunk_size: int = 2000) -> np.ndarray:
    """Encode stories to a flat uint16 token stream.

    uint16 is enough for any vocabulary below 65536, which halves the size of
    the token files compared with int32. Stories are encoded in chunks and
    converted to arrays as they go, because holding one Python integer list for
    the whole corpus costs several hundred megabytes and this machine has one.
    """
    sep = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    chunks = []
    for start in range(0, len(stories), chunk_size):
        batch = stories[start : start + chunk_size]
        ids: list[int] = []
        for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
            ids.extend(encoding.ids)
            ids.append(sep)
        chunks.append(np.asarray(ids, dtype=np.uint16))
    if not chunks:
        return np.zeros(0, dtype=np.uint16)
    return np.concatenate(chunks)


def prepare(
    raw_dir: str | Path,
    out_dir: str | Path,
    vocab_size: int = 2048,
    n_train_stories: int = 40000,
    n_valid_stories: int = 2000,
    seed: int = 0,
) -> dict:
    """Build the tokenizer and the token streams, and write a metadata file."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_stories = read_stories(raw_dir / TRAIN_FILE, n_train_stories)
    valid_stories = read_stories(raw_dir / VALID_FILE, n_valid_stories)
    if not train_stories or not valid_stories:
        raise FileNotFoundError(
            f"expected {TRAIN_FILE} and {VALID_FILE} in {raw_dir}; see the README for the download"
        )

    # The tokenizer is fit on the training stories only.
    text_dir = out_dir / "text"
    text_dir.mkdir(exist_ok=True)
    train_text = text_dir / "train.txt"
    write_stories(train_stories, train_text)

    tokenizer_path = out_dir / f"bpe{vocab_size}.json"
    train_bpe([train_text], vocab_size=vocab_size, out_path=tokenizer_path, seed=seed)
    tokenizer = load_tokenizer(tokenizer_path)

    train_ids = encode_stories(tokenizer, train_stories)
    valid_ids = encode_stories(tokenizer, valid_stories)
    train_ids.tofile(out_dir / "train.bin")
    valid_ids.tofile(out_dir / "valid.bin")

    train_chars = sum(len(s) for s in train_stories)
    valid_chars = sum(len(s) for s in valid_stories)
    meta = {
        "dataset": "TinyStories",
        "citation": "Eldan and Li, 2023, arXiv:2305.07759",
        "license": "CDLA-Sharing-1.0",
        "vocab_size": vocab_size,
        "n_merges": vocab_size - 256 - 1,
        "train_stories": len(train_stories),
        "valid_stories": len(valid_stories),
        "train_tokens": int(train_ids.size),
        "valid_tokens": int(valid_ids.size),
        "train_chars": train_chars,
        "valid_chars": valid_chars,
        "chars_per_token": train_chars / float(train_ids.size),
        "seed": seed,
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_streams(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    data_dir = Path(data_dir)
    meta = json.loads((data_dir / META_FILE).read_text(encoding="utf-8"))
    train_ids = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    valid_ids = np.fromfile(data_dir / "valid.bin", dtype=np.uint16)
    return train_ids, valid_ids, meta
