"""Train one model from a JSON config.

    python scripts/train.py --config configs/main.json
    python scripts/train.py --config configs/main.json --resume
    python scripts/train.py --config configs/main.json --max-seconds 600 --resume

Any field of the run config can be overridden on the command line, which is how
the ablation sweep reuses one script for every variant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinylm.torch_model import GPTConfig
from tinylm.trainer import TrainConfig, train


def build(args) -> tuple[GPTConfig, TrainConfig]:
    raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = GPTConfig.from_dict(raw.get("model", {}))
    run_cfg = TrainConfig(
        **{k: v for k, v in raw.get("train", {}).items() if k in TrainConfig.__dataclass_fields__}
    )
    for key in (
        "out_dir",
        "max_tokens",
        "max_seconds",
        "lr",
        "schedule",
        "seed",
        "batch_size",
        "grad_accum",
        "amp",
        "threads",
        "eval_interval_steps",
        "log_interval_steps",
    ):
        value = getattr(args, key, None)
        if value is not None:
            setattr(run_cfg, key, value)
    if args.resume:
        run_cfg.resume = True
    return model_cfg, run_cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--schedule", choices=["cosine", "linear", "constant"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--amp", choices=["off", "bf16", "fp16"])
    ap.add_argument("--threads", type=int)
    ap.add_argument("--eval-interval-steps", type=int)
    ap.add_argument("--log-interval-steps", type=int)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    model_cfg, run_cfg = build(args)
    summary = train(model_cfg, run_cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
