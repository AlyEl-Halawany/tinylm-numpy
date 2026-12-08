"""The ablation study: three axes, seeded, at a fixed token budget.

Every variant trains on the same number of tokens with the same batch shape,
the same seed set and the same evaluation windows, so the only thing that
differs between rows is the thing under test. Runs are written one at a time to
results/ablations.json, so an interrupted sweep keeps what finished.

Axes:

* depth_width  Two layers of width 136, four of width 96, six of width 80. The
               three are within 20 percent of each other in parameter count, so
               the comparison is depth against width rather than size against
               size. Two seeds each, because this is the axis where run-to-run
               noise matters most.
* schedule     Cosine decay to 10 percent of peak, linear decay to the same
               floor, and a constant learning rate. Same warmup in all three.
* vocab        BPE vocabularies of 1024, 2048 and 4096 tokens. A larger
               vocabulary packs more text into the same token budget, so
               per-token loss is not comparable across these rows; bits per
               character is, and it is what the table reports.

    python scripts/run_ablations.py --axis all --tokens 1000000
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from tinylm.bpe import DOCUMENT_SEPARATOR, load_tokenizer
from tinylm.corpus import load_streams, prepare
from tinylm.evaluate import bits_per_char, cloze_accuracy, held_out_loss
from tinylm.serving.engine import load_model
from tinylm.torch_model import GPTConfig
from tinylm.trainer import TrainConfig, fixed_eval_batches, train

RESULTS = Path("results/ablations.json")

BASE_MODEL = {
    "vocab_size": 2048,
    "block_size": 256,
    "n_layer": 4,
    "n_head": 4,
    "d_model": 96,
    "dropout": 0.0,
    "tie_weights": True,
}

AXES = {
    "depth_width": {
        "label": "Depth versus width at roughly equal parameter count",
        "seeds": [0, 1],
        "variants": [
            {"name": "l2_d136", "model": {"n_layer": 2, "d_model": 136}},
            {"name": "l4_d96", "model": {"n_layer": 4, "d_model": 96}},
            {"name": "l6_d80", "model": {"n_layer": 6, "d_model": 80}},
        ],
    },
    "schedule": {
        "label": "Learning rate schedule",
        "seeds": [0],
        "variants": [
            {"name": "cosine", "train": {"schedule": "cosine"}},
            {"name": "linear", "train": {"schedule": "linear"}},
            {"name": "constant", "train": {"schedule": "constant"}},
        ],
    },
    "vocab": {
        "label": "Tokenizer vocabulary size",
        "seeds": [0],
        "variants": [
            {"name": "v1024", "model": {"vocab_size": 1024}, "data_dir": "data/tinystories_v1024"},
            {"name": "v2048", "model": {"vocab_size": 2048}, "data_dir": "data/tinystories"},
            {"name": "v4096", "model": {"vocab_size": 4096}, "data_dir": "data/tinystories_v4096"},
        ],
    },
}


def ensure_data(data_dir: str, vocab_size: int) -> None:
    if (Path(data_dir) / "corpus_meta.json").exists():
        return
    print(f"preparing {data_dir} with vocab {vocab_size}")
    prepare("data/raw", data_dir, vocab_size=vocab_size, n_train_stories=40000, n_valid_stories=2000)


def evaluate_run(run_dir: Path, data_dir: str, n_cloze: int = 200) -> dict:
    tokenizer = load_tokenizer(str(sorted(Path(data_dir).glob("bpe*.json"))[0]))
    train_ids, valid_ids, meta = load_streams(data_dir)
    model = load_model(run_dir / "final.pt")
    model.eval()
    batches = fixed_eval_batches(valid_ids, 8, model.cfg.block_size, 16, "cpu")
    loss = held_out_loss(model, batches)
    eot = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    cloze = cloze_accuracy(
        model,
        valid_ids,
        train_ids,
        model.cfg.vocab_size,
        n_items=n_cloze,
        seed=0,
        exclude_ids=(eot,),
    )
    return {
        "val_loss": loss["loss"],
        "perplexity": loss["perplexity"],
        "bits_per_token": loss["loss"] / math.log(2.0),
        "bits_per_char": bits_per_char(loss["loss"], meta["chars_per_token"]),
        "chars_per_token": meta["chars_per_token"],
        "cloze_top1": cloze["top1_accuracy"],
        "cloze_mrr": cloze["mrr"],
        "cloze_chance": cloze["chance_accuracy"],
        "cloze_unigram_baseline": cloze["unigram_baseline_accuracy"],
        "cloze_items": cloze["items"],
        "valid_tokens": meta["valid_tokens"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="all", choices=["all", *AXES])
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--seeds", default=None, help="override the seed list, comma separated")
    ap.add_argument("--cloze-items", type=int, default=200)
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args()

    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": []}
    done = {(r["axis"], r["variant"], r["seed"]) for r in results["runs"]}
    axes = list(AXES) if args.axis == "all" else [args.axis]

    for axis in axes:
        spec = AXES[axis]
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else spec["seeds"]
        for variant in spec["variants"]:
            for seed in seeds:
                key = (axis, variant["name"], seed)
                if key in done:
                    print(f"skip {key}")
                    continue
                model_cfg = GPTConfig.from_dict({**BASE_MODEL, **variant.get("model", {})})
                data_dir = variant.get("data_dir", "data/tinystories")
                ensure_data(data_dir, model_cfg.vocab_size)
                run_dir = Path("runs/ablation") / f"{axis}_{variant['name']}_s{seed}"
                run_cfg = TrainConfig(
                    data_dir=data_dir,
                    out_dir=str(run_dir),
                    block_size=model_cfg.block_size,
                    batch_size=8,
                    grad_accum=1,
                    max_tokens=args.tokens,
                    lr=1e-3,
                    min_lr_ratio=0.1,
                    warmup_steps=50,
                    weight_decay=0.1,
                    grad_clip=1.0,
                    schedule="cosine",
                    eval_interval_steps=100,
                    eval_batches=16,
                    log_interval_steps=25,
                    seed=seed,
                    threads=1,
                )
                for field_name, value in variant.get("train", {}).items():
                    setattr(run_cfg, field_name, value)
                print(f"training {axis}/{variant['name']} seed {seed} for {args.tokens} tokens")
                summary = train(model_cfg, run_cfg)
                metrics = evaluate_run(run_dir, data_dir, n_cloze=args.cloze_items)
                row = {
                    "axis": axis,
                    "axis_label": spec["label"],
                    "variant": variant["name"],
                    "seed": seed,
                    "model": model_cfg.to_dict(),
                    "schedule": run_cfg.schedule,
                    "n_params": summary["n_params"],
                    "tokens_seen": summary["tokens_seen"],
                    "steps": summary["steps"],
                    "completed": summary["completed"],
                    "best_val_loss": summary["best_val_loss"],
                    "wall_clock_seconds": summary["wall_clock_seconds"],
                    "tokens_per_sec": summary["tokens_per_sec"],
                    "hardware": summary["hardware"],
                    "text_chars_seen": int(summary["tokens_seen"] * metrics["chars_per_token"]),
                    **metrics,
                }
                results["runs"].append(row)
                results["tokens_budget"] = args.tokens
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(json.dumps({k: row[k] for k in ("variant", "seed", "n_params", "val_loss", "bits_per_char", "cloze_top1")}))


if __name__ == "__main__":
    main()
