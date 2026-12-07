"""Command line entry point: python -m tinylm {train,sample,gradcheck}."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import Config
from .data import prepare
from .model import Model
from .sample import generate
from .train import load_checkpoint, train


def build_config(args) -> Config:
    return Config(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        attention=args.attention,
        dtype=args.dtype,
    )


def cmd_train(args) -> None:
    start_step = 0
    model = optimizer = history = samples = None

    if args.resume:
        from .optim import Adam

        model, tokenizer, optim_state, history, samples = load_checkpoint(args.resume)
        cfg = model.cfg
        optimizer = Adam(model.params)
        if optim_state is not None:
            optimizer.load_state_dict(optim_state)
        start_step = int(history["step"][-1]) if history else 0
        print(f"resuming from {args.resume} at step {start_step}")
    else:
        tokenizer, train_ids, val_ids = prepare(args.corpus, val_fraction=args.val_fraction)
        cfg = build_config(args)
        cfg.vocab_size = tokenizer.vocab_size
        samples = {}

    if args.resume:
        tokenizer, train_ids, val_ids = prepare(args.corpus, val_fraction=args.val_fraction)

    sample_at = set()
    if args.sample_interval:
        sample_at = set(range(args.sample_interval, args.steps + 1, args.sample_interval))

    result = train(
        cfg,
        train_ids,
        val_ids,
        tokenizer,
        steps=args.steps,
        batch_size=args.batch_size,
        peak_lr=args.lr,
        warmup_steps=args.warmup,
        min_lr_ratio=args.min_lr_ratio,
        seed=args.seed,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        log_every=args.log_every,
        sample_at=sample_at,
        sample_tokens=args.sample_tokens,
        sample_prompt=args.prompt,
        out_dir=args.out,
        start_step=start_step,
        model=model,
        optimizer=optimizer,
        history=history,
        samples=samples,
        max_seconds=args.max_seconds,
    )
    metrics = {
        "completed": result["completed"],
        "step": result["step"],
        "config": cfg.to_dict(),
        "n_params": result["n_params"],
        "steps": args.steps,
        "batch_size": args.batch_size,
        "initial_val_loss": result["initial_val_loss"],
        "final_val_loss": result["final_val_loss"],
        "initial_val_ppl": float(np.exp(result["initial_val_loss"])),
        "final_val_ppl": float(np.exp(result["final_val_loss"])),
        "chunk_seconds": result["chunk_seconds"],
        "history": result["history"],
        "corpus_chars": int(len(train_ids) + len(val_ids)),
        "vocab_size": tokenizer.vocab_size,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"step {result['step']}/{args.steps}  val_loss {result['final_val_loss']:.4f}  "
        f"val_ppl {np.exp(result['final_val_loss']):.2f}  "
        f"chunk {result['chunk_seconds']:.0f}s  completed={result['completed']}"
    )


def cmd_sample(args) -> None:
    model, tokenizer, _, _, _ = load_checkpoint(args.checkpoint)
    text = generate(
        model,
        tokenizer,
        prompt=args.prompt,
        n_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(args.prompt + text)


def cmd_gradcheck(args) -> None:
    from .gradcheck import check_gradients

    cfg = Config(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        d_model=args.d_model,
        attention=args.attention,
        dtype="float64",
    )
    model = Model(cfg, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, cfg.vocab_size, size=(args.batch_size, cfg.block_size))
    targets = rng.integers(0, cfg.vocab_size, size=(args.batch_size, cfg.block_size))
    _, summary = check_gradients(model, idx, targets, max_per_tensor=args.max_per_tensor)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit("gradient check failed")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="tinylm", description="A transformer language model in plain NumPy.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_model_args(p, dtype_default="float32"):
        p.add_argument("--vocab-size", type=int, default=65)
        p.add_argument("--block-size", type=int, default=64)
        p.add_argument("--n-layer", type=int, default=3)
        p.add_argument("--n-head", type=int, default=4)
        p.add_argument("--d-model", type=int, default=96)
        p.add_argument("--attention", default="causal", choices=["causal", "meanpool"])
        p.add_argument("--dtype", default=dtype_default)

    p_train = sub.add_parser("train", help="train a model")
    add_model_args(p_train)
    p_train.add_argument("--corpus", default=str(Path(__file__).resolve().parent.parent / "data" / "alice.txt"))
    p_train.add_argument("--steps", type=int, default=1500)
    p_train.add_argument("--batch-size", type=int, default=24)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--warmup", type=int, default=100)
    p_train.add_argument("--min-lr-ratio", type=float, default=0.1)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--eval-interval", type=int, default=100)
    p_train.add_argument("--eval-batches", type=int, default=20)
    p_train.add_argument("--log-every", type=int, default=50)
    p_train.add_argument("--sample-interval", type=int, default=500)
    p_train.add_argument("--sample-tokens", type=int, default=200)
    p_train.add_argument("--prompt", default="\n")
    p_train.add_argument("--val-fraction", type=float, default=0.1)
    p_train.add_argument("--out", default="runs/base")
    p_train.add_argument("--resume", default=None, help="checkpoint directory to continue from")
    p_train.add_argument("--max-seconds", type=float, default=None, help="stop cleanly after this many seconds")
    p_train.set_defaults(func=cmd_train)

    p_sample = sub.add_parser("sample", help="generate text from a checkpoint")
    p_sample.add_argument("--checkpoint", required=True)
    p_sample.add_argument("--prompt", default="\n")
    p_sample.add_argument("--tokens", type=int, default=300)
    p_sample.add_argument("--temperature", type=float, default=1.0)
    p_sample.add_argument("--top-k", type=int, default=None)
    p_sample.add_argument("--seed", type=int, default=0)
    p_sample.set_defaults(func=cmd_sample)

    p_grad = sub.add_parser("gradcheck", help="compare analytic gradients with finite differences")
    add_model_args(p_grad, dtype_default="float64")
    p_grad.add_argument("--batch-size", type=int, default=2)
    p_grad.add_argument("--seed", type=int, default=0)
    p_grad.add_argument("--max-per-tensor", type=int, default=None)
    p_grad.set_defaults(func=cmd_gradcheck)

    args = parser.parse_args(argv)
    args.func(args)
