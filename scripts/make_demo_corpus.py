"""Build a tiny corpus in TinyStories format from the bundled public-domain text.

This exists so the test suite and CI can run the whole pipeline (tokenizer,
training, evaluation, serving) in about a minute, without downloading the real
TinyStories files. The stories are paragraphs of `data/alice.txt`, one per
line, separated by the same `<|endoftext|>` marker the real corpus uses.

Nothing in this repository reports a number from this demo corpus. It is a
smoke test, and results/ only ever holds runs on TinyStories.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SEPARATOR = "<|endoftext|>"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/alice.txt")
    ap.add_argument("--out", default="data/raw_demo")
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--valid", type=int, default=30)
    args = ap.parse_args()

    paragraphs = [p.strip().replace("\n", " ") for p in Path(args.source).read_text(encoding="utf-8").split("\n\n")]
    paragraphs = [p for p in paragraphs if len(p) > 40]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = args.train + args.valid
    if len(paragraphs) < total:
        raise SystemExit(f"need {total} paragraphs, found {len(paragraphs)}")
    train, valid = paragraphs[: args.train], paragraphs[args.train : total]
    for name, rows in (("TinyStories-train.txt", train), ("TinyStories-valid.txt", valid)):
        with (out / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(row + "\n" + SEPARATOR + "\n")
    print(f"wrote {len(train)} train and {len(valid)} valid paragraphs to {out}")


if __name__ == "__main__":
    main()
