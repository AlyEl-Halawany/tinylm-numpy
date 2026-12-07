"""The training loop, with checkpointing so a run can be stopped and resumed.

The learning rate schedule is computed from the global step, not from how long
the current process has been running, so a run split into several processes
trains exactly as long as the schedule says it does.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import Config
from .data import get_batch
from .model import Model
from .optim import Adam, lr_at
from .sample import generate


def estimate_loss(model, ids, batch_size, block_size, batches, rng):
    """Average cross entropy over a few random batches."""
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(ids, batch_size, block_size, rng)
        total += model.loss(x, y)
    return total / batches


def train_step(model, optimizer, x, y, lr):
    """One forward pass, one backward pass, one optimizer update."""
    loss, grads = model.loss_and_grads(x, y)
    optimizer.step(model.params, grads, lr)
    return loss


def empty_history() -> dict:
    return {"step": [], "train_loss": [], "val_loss": [], "lr": [], "elapsed": []}


def train(
    cfg: Config,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    tokenizer,
    steps: int = 1500,
    batch_size: int = 24,
    peak_lr: float = 3e-3,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.1,
    seed: int = 0,
    eval_interval: int = 100,
    eval_batches: int = 12,
    log_every: int = 100,
    sample_at=(),
    sample_tokens: int = 200,
    sample_prompt: str = "\n",
    out_dir: str | Path | None = None,
    verbose: bool = True,
    start_step: int = 0,
    model: Model | None = None,
    optimizer: Adam | None = None,
    history: dict | None = None,
    samples: dict | None = None,
    max_seconds: float | None = None,
):
    """Train, resuming from start_step if a previous run stopped early.

    max_seconds stops the run cleanly between steps, which is what makes a long
    run possible on a machine that cannot keep a process alive for the whole
    thing. The checkpoint written at the end is a complete resume point.
    """
    # A fresh generator per chunk, seeded from the global step, keeps a resumed
    # run reproducible without having to serialize the generator itself.
    rng = np.random.default_rng(seed + 1 + 7919 * start_step)
    if model is None:
        model = Model(cfg, seed=seed)
    if optimizer is None:
        optimizer = Adam(model.params)
    if history is None:
        history = empty_history()
    if samples is None:
        samples = {}

    sample_at = set(sample_at) - set(samples.keys())

    if start_step == 0:
        initial_val = estimate_loss(model, val_ids, batch_size, cfg.block_size, eval_batches, rng)
        history["step"].append(0)
        history["train_loss"].append(float("nan"))
        history["val_loss"].append(initial_val)
        history["lr"].append(lr_at(0, peak_lr, warmup_steps, steps, min_lr_ratio))
        history["elapsed"].append(0.0)
        if verbose:
            print(f"step 0  val_loss {initial_val:.4f}  val_ppl {np.exp(initial_val):.2f}")

    chunk_start = time.time()
    step = start_step
    while step < steps:
        step += 1
        lr = lr_at(step - 1, peak_lr, warmup_steps, steps, min_lr_ratio)
        x, y = get_batch(train_ids, batch_size, cfg.block_size, rng)
        loss = train_step(model, optimizer, x, y, lr)

        if step % log_every == 0 and verbose:
            print(f"step {step}  batch_loss {loss:.4f}  lr {lr:.2e}  {time.time() - chunk_start:.1f}s")

        if step % eval_interval == 0 or step == steps:
            train_est = estimate_loss(model, train_ids, batch_size, cfg.block_size, eval_batches, rng)
            val_est = estimate_loss(model, val_ids, batch_size, cfg.block_size, eval_batches, rng)
            history["step"].append(step)
            history["train_loss"].append(train_est)
            history["val_loss"].append(val_est)
            history["lr"].append(lr)
            history["elapsed"].append(time.time() - chunk_start)
            if verbose:
                print(
                    f"step {step}  eval  train {train_est:.4f}  val {val_est:.4f}  "
                    f"val_ppl {np.exp(val_est):.2f}"
                )

        if step in sample_at:
            text = generate(model, tokenizer, prompt=sample_prompt, n_tokens=sample_tokens, seed=seed)
            samples[step] = text
            if verbose:
                print(f"--- sample at step {step} ---\n{text}\n")

        if max_seconds is not None and time.time() - chunk_start > max_seconds:
            if verbose:
                print(f"time budget reached at step {step}, stopping cleanly")
            break

    completed = step >= steps
    if out_dir is not None:
        save_checkpoint(model, tokenizer, out_dir, history, samples, optimizer)

    return {
        "model": model,
        "optimizer": optimizer,
        "history": history,
        "samples": samples,
        "step": step,
        "completed": completed,
        "initial_val_loss": history["val_loss"][0],
        "final_val_loss": history["val_loss"][-1],
        "chunk_seconds": time.time() - chunk_start,
        "n_params": model.n_params,
    }


def save_checkpoint(model, tokenizer, out_dir, history=None, samples=None, optimizer=None):
    """Write parameters, config, tokenizer, optimizer state and metrics."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "params.npz", **model.params)
    (out / "config.json").write_text(model.cfg.to_json(), encoding="utf-8")
    tokenizer.save(str(out / "tokenizer.json"))
    if optimizer is not None:
        np.savez(
            out / "optim.npz",
            t=np.array([optimizer.t]),
            **{f"m/{k}": v for k, v in optimizer.m.items()},
            **{f"v/{k}": v for k, v in optimizer.v.items()},
        )
    if history is not None:
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if samples is not None:
        (out / "samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")


def load_checkpoint(path):
    """Read a checkpoint written by save_checkpoint.

    Returns the model, the tokenizer, the optimizer state, the history and the
    samples recorded so far.
    """
    from .tokenizer import CharTokenizer

    path = Path(path)
    cfg = Config.from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
    tokenizer = CharTokenizer.load(str(path / "tokenizer.json"))
    with np.load(path / "params.npz") as data:
        params = {k: data[k] for k in data.files}
    model = Model(cfg, params=params)

    optimizer_state = None
    optim_path = path / "optim.npz"
    if optim_path.exists():
        with np.load(optim_path) as data:
            optimizer_state = {
                "t": int(data["t"][0]),
                "m": {k[2:]: data[k] for k in data.files if k.startswith("m/")},
                "v": {k[2:]: data[k] for k in data.files if k.startswith("v/")},
            }

    history = None
    history_path = path / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))

    samples = {}
    samples_path = path / "samples.json"
    if samples_path.exists():
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
        samples = {int(k): v for k, v in samples.items()}

    return model, tokenizer, optimizer_state, history, samples
