"""Measure float32 against bfloat16 autocast on this machine.

The point of the script is that the answer depends on the hardware, so it is
measured rather than assumed. On a GPU with tensor cores bfloat16 is a large
win. On the CPU in this repository's reference environment it was a loss, which
is why the CPU configuration keeps float32.

    python scripts/bench_precision.py --config configs/main.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tinylm.torch_model import GPT, GPTConfig


def measure(model, amp: str, batch: int, block: int, steps: int, device: str) -> dict:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, model.cfg.vocab_size, (batch, block), device=device)
    y = torch.randint(0, model.cfg.vocab_size, (batch, block), device=device)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    autocast = torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=dtype, enabled=amp != "off")
    scaler = torch.amp.GradScaler(enabled=(amp == "fp16" and device.startswith("cuda")))
    for _ in range(2):
        with autocast:
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        with autocast:
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "amp": amp,
        "seconds": round(elapsed, 3),
        "tokens_per_sec": round(steps * batch * block / elapsed, 1),
        "final_step_loss": round(float(loss.detach()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/main.json")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", default="results/precision.json")
    args = ap.parse_args()

    raw = json.loads(Path(args.config).read_text())
    model_cfg = GPTConfig.from_dict(raw["model"])
    train_cfg = raw["train"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = min(train_cfg.get("batch_size", 8), 8)
    block = model_cfg.block_size

    rows = []
    for amp in ("off", "bf16"):
        if amp == "fp16" and device == "cpu":
            continue
        torch.manual_seed(0)
        model = GPT(model_cfg).to(device)
        rows.append(measure(model, amp, batch, block, args.steps, device))
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    base = rows[0]["tokens_per_sec"]
    for row in rows:
        row["speedup_vs_float32"] = round(row["tokens_per_sec"] / base, 2)
    result = {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if device.startswith("cuda") else None,
        "batch": batch,
        "block_size": block,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
