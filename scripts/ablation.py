"""Ablation: how much does the attention block actually buy?

Two questions, both answered with the same budget, the same seed and the same
data order so that only the thing under test changes:

1. How many attention heads? One head, two, four, eight, all with the same
   d_model, so total parameter count stays close and only the split changes.
2. Does attention matter at all? The "meanpool" variant keeps the value
   projection but replaces the attention weights with a fixed causal running
   mean, so the model can still mix positions but cannot learn which positions
   to mix.

Writes results/ablation.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from tinylm.config import Config
from tinylm.data import prepare
from tinylm.train import train

STEPS = 500
BATCH = 16
BLOCK = 48
D_MODEL = 64
N_LAYER = 3
SEED = 0
EVAL_BATCHES = 10

VARIANTS = [
    ("causal_1head", 1, "causal"),
    ("causal_2head", 2, "causal"),
    ("causal_4head", 4, "causal"),
    ("causal_8head", 8, "causal"),
    ("meanpool_4head", 4, "meanpool"),
]


def run_variant(label, tokenizer, train_ids, val_ids, n_head, attention):
    cfg = Config(
        vocab_size=tokenizer.vocab_size,
        block_size=BLOCK,
        n_layer=N_LAYER,
        n_head=n_head,
        d_model=D_MODEL,
        attention=attention,
    )
    started = time.time()
    result = train(
        cfg,
        train_ids,
        val_ids,
        tokenizer,
        steps=STEPS,
        batch_size=BATCH,
        peak_lr=3e-3,
        warmup_steps=100,
        seed=SEED,
        eval_interval=STEPS,
        eval_batches=EVAL_BATCHES,
        log_every=STEPS,
        out_dir=None,
        verbose=True,
    )
    entry = {
        "label": label,
        "n_head": n_head,
        "head_dim": cfg.head_dim,
        "attention": attention,
        "n_params": result["n_params"],
        "steps": STEPS,
        "initial_val_loss": result["initial_val_loss"],
        "final_val_loss": result["final_val_loss"],
        "final_val_ppl": float(np.exp(result["final_val_loss"])),
        "elapsed_seconds": time.time() - started,
    }
    print(json.dumps(entry), flush=True)
    return entry


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the ablation sweep, or part of it.")
    parser.add_argument("--only", nargs="*", default=None, help="labels to run in this process")
    args = parser.parse_args()

    tokenizer, train_ids, val_ids = prepare()
    path = Path("results/ablation.json")

    # Merge into an existing file so the sweep can be split across processes.
    existing = {}
    if path.exists():
        for entry in json.loads(path.read_text(encoding="utf-8")).get("runs", []):
            existing[entry["label"]] = entry

    for label, n_head, attention in VARIANTS:
        if args.only and label not in args.only:
            continue
        existing[label] = run_variant(label, tokenizer, train_ids, val_ids, n_head, attention)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({**meta(), "runs": [existing[k] for k, _, _ in VARIANTS if k in existing]}, indent=2),
            encoding="utf-8",
        )

    print(f"wrote {path}")


def meta() -> dict:
    return {
        "steps": STEPS,
        "batch_size": BATCH,
        "block_size": BLOCK,
        "d_model": D_MODEL,
        "n_layer": N_LAYER,
        "seed": SEED,
        "eval_batches": EVAL_BATCHES,
    }


if __name__ == "__main__":
    main()
