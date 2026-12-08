"""Evaluate a trained checkpoint and write results/eval_<name>.json.

Runs the three measurements described in tinylm/evaluate.py: held-out loss and
perplexity, the frequency-matched cloze task, and generation statistics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinylm.bpe import DOCUMENT_SEPARATOR, load_tokenizer
from tinylm.corpus import load_streams
from tinylm.evaluate import bits_per_char, cloze_accuracy, generation_stats, held_out_loss
from tinylm.serving.engine import load_model
from tinylm.trainer import fixed_eval_batches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default="data/tinystories")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cloze-items", type=int, default=400)
    ap.add_argument("--gen-prompts", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    tokenizer_path = args.tokenizer or str(sorted(data_dir.glob("bpe*.json"))[0])
    tokenizer = load_tokenizer(tokenizer_path)
    train_ids, valid_ids, meta = load_streams(data_dir)
    model = load_model(args.checkpoint)
    model.eval()

    block = model.cfg.block_size
    batches = fixed_eval_batches(valid_ids, 8, block, 32, "cpu")
    loss = held_out_loss(model, batches)
    eot = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    cloze = cloze_accuracy(
        model,
        valid_ids,
        train_ids,
        model.cfg.vocab_size,
        n_items=args.cloze_items,
        seed=args.seed,
        exclude_ids=(eot,),
    )
    gen = generation_stats(
        model,
        tokenizer,
        valid_ids,
        n_prompts=args.gen_prompts,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    result = {
        "checkpoint": args.checkpoint,
        "vocab_size": model.cfg.vocab_size,
        "block_size": block,
        "n_params": model.n_params,
        "held_out": {
            **loss,
            "bits_per_token": loss["loss"] / 0.6931471805599453,
            "bits_per_char": bits_per_char(loss["loss"], meta["chars_per_token"]),
            "chars_per_token": meta["chars_per_token"],
        },
        "cloze": cloze,
        "generation": gen,
        "corpus": {k: meta[k] for k in ("train_stories", "train_tokens", "valid_tokens")},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "generation"}, indent=2))
    print("generation:", json.dumps({k: v for k, v in gen.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
