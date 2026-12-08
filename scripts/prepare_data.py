"""Data preparation: turn the TinyStories text files into token streams.

The two text files are not committed to this repository (they are 1.9 GB). Get
them with:

    mkdir -p data/raw && cd data/raw
    curl -LO https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt
    curl -LO https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt

Then run this script. It trains the BPE tokenizer on the training stories only,
encodes both splits to uint16 token streams, and writes corpus_meta.json with
the exact counts used by every run.
"""

from __future__ import annotations

import argparse
import json

from tinylm.corpus import prepare


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/tinystories")
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--train-stories", type=int, default=40000)
    ap.add_argument("--valid-stories", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    meta = prepare(
        args.raw_dir,
        args.out_dir,
        vocab_size=args.vocab_size,
        n_train_stories=args.train_stories,
        n_valid_stories=args.valid_stories,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
