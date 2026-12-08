"""Training loop for the PyTorch path.

What is in here, and why each piece is here:

* Mixed precision. `amp` turns on autocast. On CPU today it is off, because
  bfloat16 on one core is slower than float32; on a GPU `--amp bf16` is one flag
  away. The code path is the same either way, so the switch is tested, not
  aspirational.
* Gradient accumulation. The batch that the optimizer sees is
  `batch_size * grad_accum` sequences. That is how a 4k token step fits in 1 GB
  of RAM, and it is the same mechanism a GPU run uses to reach a large batch.
* Gradient clipping before the optimizer step, on the accumulated gradient.
* Checkpointing that can be resumed exactly: model, optimizer moments, step,
  token cursor, learning-rate schedule position and the RNG state all go into
  the file, so a run split across several processes is the same run.
* A token budget rather than a step budget. Runs of different widths and depths
  then see exactly the same number of tokens, which is what makes the ablation
  table a fair comparison.
* A JSONL log per logged step and a `run_meta.json` with the hardware, the
  parameter count and the wall clock, so every number in the report can be
  traced to a run that recorded how it was produced.
"""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .torch_model import GPT, GPTConfig


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "runs/main"
    block_size: int = 256
    batch_size: int = 8
    grad_accum: int = 2
    max_tokens: int = 4_000_000
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    schedule: str = "cosine"
    amp: str = "off"
    eval_interval_steps: int = 50
    eval_batches: int = 32
    log_interval_steps: int = 10
    seed: int = 0
    verbose: bool = True
    device: str = "cpu"
    threads: int = 1
    max_seconds: float | None = None
    resume: bool = False

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.grad_accum * self.block_size

    @property
    def total_steps(self) -> int:
        return max(1, math.ceil(self.max_tokens / self.tokens_per_step))


def lr_at(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    schedule: str,
    min_lr_ratio: float,
) -> float:
    """Learning rate at a global step.

    `cosine` warms up linearly then decays on a cosine to `min_lr_ratio` of the
    peak. `linear` decays on a straight line to the same floor. `constant` holds
    the peak after warmup, which is the control condition for the schedule
    ablation.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return peak_lr
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    floor = peak_lr * min_lr_ratio
    if schedule == "linear":
        return peak_lr + (floor - peak_lr) * progress
    if schedule == "cosine":
        return floor + 0.5 * (peak_lr - floor) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule: {schedule}")


class TokenBatcher:
    """Contiguous windows over a token stream, in order, wrapping at the end."""

    def __init__(self, ids: np.ndarray, batch_size: int, block_size: int, cursor: int = 0):
        self.ids = ids
        self.batch_size = batch_size
        self.block_size = block_size
        self.cursor = cursor

    def next_batch(self, device: str = "cpu"):
        need = self.batch_size * (self.block_size + 1)
        if self.cursor + need > len(self.ids):
            self.cursor = 0
        chunk = self.ids[self.cursor : self.cursor + need].astype(np.int64)
        self.cursor += need
        windows = chunk.reshape(self.batch_size, self.block_size + 1)
        x = windows[:, :-1].copy()
        y = windows[:, 1:].copy()
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def fixed_eval_batches(ids: np.ndarray, batch_size: int, block_size: int, n_batches: int, device: str):
    """Non-overlapping windows from the start of the validation stream.

    The same windows are used for every run and every checkpoint, so validation
    numbers are comparable across the ablation table.
    """
    span = batch_size * (block_size + 1)
    need = n_batches * span
    if len(ids) < need:
        n_batches = max(1, len(ids) // span)
    batches = []
    for i in range(n_batches):
        start = i * span
        chunk = ids[start : start + span].astype(np.int64)
        windows = chunk.reshape(batch_size, block_size + 1)
        x = windows[:, :-1].copy()
        y = windows[:, 1:].copy()
        batches.append((torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)))
    return batches


@torch.no_grad()
def evaluate(model: GPT, batches) -> float:
    """Mean cross entropy over a fixed list of batches, weighted by token count."""
    model.eval()
    total, n = 0.0, 0
    for x, y in batches:
        _, loss, _ = model(x, y)
        total += float(loss) * x.numel()
        n += x.numel()
    model.train()
    return total / max(1, n)


def _autocast_context(cfg: TrainConfig):
    if cfg.amp == "off":
        return torch.autocast(device_type="cpu", enabled=False)
    if cfg.device.startswith("cpu") and cfg.amp == "fp16":
        raise ValueError("fp16 autocast on CPU is not supported by this trainer; use bf16 or off")
    dtype = torch.bfloat16 if cfg.amp == "bf16" else torch.float16
    device_type = "cuda" if cfg.device.startswith("cuda") else "cpu"
    return torch.autocast(device_type=device_type, dtype=dtype, enabled=True)


def hardware_info(device: str) -> dict:
    info = {
        "device": device,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": torch.get_num_threads(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def train(model_cfg: GPTConfig, cfg: TrainConfig) -> dict:
    """Run one training job and return its summary. Resumable and time-boxed."""
    from .corpus import load_streams

    # The block size is a property of the model, not of the run, so the run
    # config always takes the model's value.
    cfg.block_size = model_cfg.block_size
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids, valid_ids, meta = load_streams(cfg.data_dir)

    model = GPT(model_cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(
        model.param_groups(cfg.weight_decay),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler(enabled=(cfg.amp == "fp16" and cfg.device.startswith("cuda")))

    batcher = TokenBatcher(train_ids, cfg.batch_size, cfg.block_size)
    eval_batches = fixed_eval_batches(valid_ids, cfg.batch_size, cfg.block_size, cfg.eval_batches, cfg.device)

    state = {"step": 0, "tokens_seen": 0, "best_val": float("inf"), "elapsed": 0.0}
    ckpt_path = out_dir / "ckpt.pt"
    if cfg.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        state.update(ckpt["state"])
        batcher.cursor = ckpt["cursor"]
        torch.set_rng_state(ckpt["torch_rng"])
        print(f"resumed at step {state['step']} ({state['tokens_seen']} tokens)")

    log_path = out_dir / "metrics.jsonl"
    total_steps = cfg.total_steps
    model.train()
    started = time.time()
    last_log = started
    history = []

    if state["step"] == 0:
        val = evaluate(model, eval_batches)
        state["best_val"] = val
        history.append({"step": 0, "tokens": 0, "val_loss": val, "train_loss": None, "lr": 0.0, "elapsed": 0.0})
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(history[-1]) + "\n")

    while state["step"] < total_steps:
        if cfg.max_seconds is not None and (time.time() - started) > cfg.max_seconds:
            break
        step = state["step"]
        lr = lr_at(step, total_steps, cfg.lr, cfg.warmup_steps, cfg.schedule, cfg.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum):
            x, y = batcher.next_batch(cfg.device)
            with _autocast_context(cfg):
                _, loss, _ = model(x, y)
            scaler.scale(loss / cfg.grad_accum).backward()
            accum_loss += float(loss.detach()) / cfg.grad_accum
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        state["step"] = step + 1
        state["tokens_seen"] += cfg.tokens_per_step

        if state["step"] % cfg.log_interval_steps == 0 or state["step"] == total_steps:
            now = time.time()
            elapsed = state["elapsed"] + (now - started)
            row = {
                "step": state["step"],
                "tokens": state["tokens_seen"],
                "train_loss": accum_loss,
                "lr": lr,
                "tokens_per_sec": (state["tokens_seen"] / elapsed) if elapsed > 0 else 0.0,
                "elapsed": elapsed,
            }
            history.append(row)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if cfg.verbose:
                print(
                    f"step {state['step']}/{total_steps} "
                    f"tokens {state['tokens_seen']:,} "
                    f"train_loss {accum_loss:.4f} lr {lr:.2e} "
                    f"{row['tokens_per_sec']:,.0f} tok/s",
                    flush=True,
                )
            last_log = now

        if state["step"] % cfg.eval_interval_steps == 0 or state["step"] == total_steps:
            val = evaluate(model, eval_batches)
            elapsed = state["elapsed"] + (time.time() - started)
            row = {"step": state["step"], "tokens": state["tokens_seen"], "val_loss": val, "elapsed": elapsed}
            history.append(row)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            if cfg.verbose:
                print(
                    f"step {state['step']}/{total_steps} val_loss {val:.4f} "
                    f"ppl {math.exp(val):.2f} elapsed {elapsed/60:.1f} min",
                    flush=True,
                )
            if val < state["best_val"]:
                state["best_val"] = val
                torch.save({"model": model.state_dict(), "model_cfg": model_cfg.to_dict(), "step": state["step"]}, out_dir / "best.pt")
            _save_checkpoint(ckpt_path, model, optimizer, scaler, state, batcher.cursor, model_cfg)

    elapsed = state["elapsed"] + (time.time() - started)
    _save_checkpoint(ckpt_path, model, optimizer, scaler, state, batcher.cursor, model_cfg)
    torch.save({"model": model.state_dict(), "model_cfg": model_cfg.to_dict(), "step": state["step"]}, out_dir / "final.pt")

    summary = {
        "out_dir": str(out_dir),
        "model": model_cfg.to_dict(),
        "train": asdict(cfg),
        "n_params": model.n_params,
        "n_params_non_embedding": model.n_params_non_embedding,
        "steps": state["step"],
        "total_steps_planned": total_steps,
        "tokens_seen": state["tokens_seen"],
        "completed": state["step"] >= total_steps,
        "best_val_loss": state["best_val"],
        "final_val_loss": history[-1].get("val_loss") if history else None,
        "wall_clock_seconds": round(elapsed, 1),
        "tokens_per_sec": round(state["tokens_seen"] / elapsed, 1) if elapsed > 0 else None,
        "hardware": hardware_info(cfg.device),
        "corpus": {k: meta[k] for k in ("dataset", "license", "vocab_size", "train_stories", "train_tokens", "valid_tokens")},
        "history": history,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_checkpoint(path: Path, model, optimizer, scaler, state, cursor, model_cfg=None) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "model_cfg": None if model_cfg is None else model_cfg.to_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "state": state,
            "cursor": cursor,
            "torch_rng": torch.get_rng_state(),
        },
        path,
    )
