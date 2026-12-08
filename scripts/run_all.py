"""One command: detect the hardware, size the run, train, evaluate, ablate, plot.

    python scripts/run_all.py --out results/my_run

What it does, in order:

1. Detects the device. On CUDA it reads the card's total VRAM and picks a model
   size from it, because an RTX 3050 ships with 4, 6 or 8 GB and guessing wrong
   either wastes the card or runs out of memory. Without CUDA it falls back to
   the CPU profile that produced the numbers in REPORT.md.
2. Measures real throughput on this machine with a short probe, then sizes the
   token budget to fit the requested training time. Nothing about the run is
   assumed from the hardware name; the budget comes from a measurement.
3. Downloads and prepares the corpus if it is not there yet.
4. Trains the main model, evaluating on held-out data as it goes, resumably.
5. Evaluates it: held-out loss, the cloze task, generation statistics.
6. Runs the three ablation axes at a smaller shared budget, one configuration at
   a time, skipping any that already finished and recording failures without
   stopping the sweep.
7. Writes every artifact into the output directory: metrics as JSONL, the
   evaluation as JSON, the ablation table as JSON and Markdown, figures, and a
   summary.

Everything is resumable: run the same command again and it picks up where it
stopped. Nothing needs an API key and nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import torch

from tinylm.bpe import DOCUMENT_SEPARATOR, load_tokenizer
from tinylm.corpus import load_streams, prepare
from tinylm.evaluate import bits_per_char, cloze_accuracy, generation_stats, held_out_loss
from tinylm.quantize import quantize_dynamic_int8
from tinylm.serving.engine import load_model
from tinylm.torch_model import GPT, GPTConfig
from tinylm.trainer import TrainConfig, fixed_eval_batches, train

DATA_URLS = {
    "TinyStories-train.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
    "TinyStories-valid.txt": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
}

# (max VRAM in GB, profile name, model shape, batch, accumulation, token cap)
PROFILES = [
    (0.0, "cpu", {"n_layer": 4, "n_head": 4, "d_model": 128}, 8, 2, 8_000_000),
    (4.5, "gpu-4gb", {"n_layer": 4, "n_head": 8, "d_model": 256}, 16, 2, 25_000_000),
    (6.5, "gpu-6gb", {"n_layer": 6, "n_head": 8, "d_model": 320}, 16, 2, 45_000_000),
    (9.0, "gpu-8gb", {"n_layer": 6, "n_head": 6, "d_model": 384}, 16, 2, 70_000_000),
    (16.0, "gpu-12gb", {"n_layer": 8, "n_head": 8, "d_model": 512}, 24, 2, 120_000_000),
    (1e9, "gpu-large", {"n_layer": 8, "n_head": 8, "d_model": 512}, 32, 2, 200_000_000),
]

BLOCK_SIZE = 256
VOCAB_SIZE = 8192
ABLATION_AXES = {
    "depth_width": [
        {"name": "l2_wide", "model": {"n_layer": 2, "d_model": 136}},
        {"name": "l4_mid", "model": {"n_layer": 4, "d_model": 96}},
        {"name": "l6_narrow", "model": {"n_layer": 6, "d_model": 80}},
    ],
    "schedule": [
        {"name": "cosine", "train": {"schedule": "cosine"}},
        {"name": "linear", "train": {"schedule": "linear"}},
        {"name": "constant", "train": {"schedule": "constant"}},
    ],
    "vocab": [
        {"name": "v1024", "model": {"vocab_size": 1024}},
        {"name": "v2048", "model": {"vocab_size": 2048}},
        {"name": "v4096", "model": {"vocab_size": 4096}},
    ],
}
EXTRA_SEEDS = {"depth_width": [0, 1]}


class Tee:
    """Write everything printed to a log file as well as the terminal."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, data: str) -> None:
        self.stdout.write(data)
        self.file.write(data)

    def flush(self) -> None:
        self.stdout.flush()
        self.file.flush()


def detect_hardware() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
        "vram_gb": 0.0,
        "bf16": False,
        "gpu_name": None,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info.update(
            device="cuda",
            vram_gb=round(props.total_memory / 1e9, 2),
            gpu_name=props.name,
            bf16=bool(torch.cuda.is_bf16_supported()),
        )
    return info


def choose_profile(hardware: dict) -> dict:
    for max_vram, name, model, batch, accum, cap in PROFILES:
        if hardware["vram_gb"] <= max_vram:
            return {
                "name": name,
                "model": model,
                "batch_size": batch,
                "grad_accum": accum,
                "token_cap": cap,
            }
    return {"name": "cpu", "model": PROFILES[0][2], "batch_size": 8, "grad_accum": 2, "token_cap": 8_000_000}


def probe_throughput(device: str, amp: str, block_size: int, vocab: int, profile: dict) -> float:
    """Measure tokens per second on this machine with a short real run."""
    model = GPT(GPTConfig(vocab_size=vocab, block_size=block_size, **profile["model"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, vocab, (profile["batch_size"], block_size), device=device)
    y = torch.randint(0, vocab, (profile["batch_size"], block_size), device=device)
    autocast = torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16 if amp == "bf16" else torch.float16, enabled=amp != "off")
    for _ in range(2):
        with autocast:
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.time()
    steps = 6
    for _ in range(steps):
        with autocast:
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.time() - start
    tokens_per_sec = steps * profile["batch_size"] * block_size / elapsed
    del model, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return tokens_per_sec


def ensure_corpus(raw_dir: Path, data_dir: Path, vocab: int, stories: int, valid_stories: int) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in DATA_URLS.items():
        target = raw_dir / name
        if not target.exists() or target.stat().st_size < 1_000_000:
            print(f"downloading {name} (about 1.9 GB for the train file)")
            urllib.request.urlretrieve(url, target)
    if (data_dir / "corpus_meta.json").exists():
        meta = json.loads((data_dir / "corpus_meta.json").read_text())
        if meta.get("vocab_size") == vocab and meta.get("train_stories", 0) >= stories:
            return meta
    print(f"preparing {data_dir} with vocab {vocab} on {stories} stories")
    return prepare(str(raw_dir), str(data_dir), vocab_size=vocab, n_train_stories=stories, n_valid_stories=valid_stories)


def evaluate_checkpoint(run_dir: Path, data_dir: Path, out_path: Path, cloze_items: int = 400) -> dict:
    tokenizer = load_tokenizer(str(sorted(data_dir.glob("bpe*.json"))[0]))
    train_ids, valid_ids, meta = load_streams(data_dir)
    model = load_model(run_dir / "final.pt")
    model.eval()
    batches = fixed_eval_batches(valid_ids, 8, model.cfg.block_size, 32, "cpu")
    loss = held_out_loss(model, batches)
    eot = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    cloze = cloze_accuracy(model, valid_ids, train_ids, model.cfg.vocab_size, n_items=cloze_items, seed=0, exclude_ids=(eot,))
    gen = generation_stats(model, tokenizer, valid_ids, n_prompts=8, max_new_tokens=128, seed=0)
    result = {
        "checkpoint": str(run_dir / "final.pt"),
        "n_params": model.n_params,
        "held_out": {**loss, "bits_per_char": bits_per_char(loss["loss"], meta["chars_per_token"])},
        "cloze": cloze,
        "generation": gen,
        "corpus": {k: meta[k] for k in ("train_stories", "train_tokens", "valid_tokens", "chars_per_token")},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def ablation_rows(runs: list[dict]) -> str:
    lines = ["| Axis | Variant | Params | Val loss | Bits/char | Cloze top-1 | Tokens |", "|---|---|---|---|---|---|---|"]
    for row in runs:
        lines.append(
            f"| {row['axis']} | {row['variant']} | {row['n_params']:,} | {row['val_loss']:.4f} | "
            f"{row['bits_per_char']:.4f} | {row['cloze_top1']:.3f} | {row['tokens_seen']:,} |"
        )
    return "\n".join(lines)


def run_one(tag: str, model_cfg: GPTConfig, run_cfg: TrainConfig) -> dict:
    run_dir = Path(run_cfg.out_dir)
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing.get("completed"):
            print(f"[skip] {tag} already finished ({existing['tokens_seen']:,} tokens)")
            return existing
        run_cfg.resume = True
    print(f"[run ] {tag}: {model_cfg.n_layer}L d{model_cfg.d_model} {run_cfg.max_tokens:,} tokens")
    return train(model_cfg, run_cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--data-dir", default=None, help="defaults to data/tinystories_v<vocab>")
    ap.add_argument("--minutes", type=float, default=45.0, help="target training time for the main run")
    ap.add_argument("--ablation-minutes", type=float, default=60.0, help="target time for the whole sweep")
    ap.add_argument("--stories", type=int, default=200000)
    ap.add_argument("--valid-stories", type=int, default=5000)
    ap.add_argument("--preset", default="auto", choices=["auto", "cpu", "gpu-4gb", "gpu-6gb", "gpu-8gb", "gpu-12gb", "gpu-large"])
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "logs" / "run.log")

    hardware = detect_hardware()
    profile = choose_profile(hardware) if args.preset == "auto" else next(p for p in PROFILES if p[1] == args.preset)
    if isinstance(profile, tuple):
        profile = {"name": profile[1], "model": profile[2], "batch_size": profile[3], "grad_accum": profile[4], "token_cap": profile[5]}
    amp = "off" if hardware["device"] == "cpu" else ("bf16" if hardware["bf16"] else "fp16")

    print("=" * 72)
    print(f"tinylm full run into {out}")
    print(f"device: {hardware['device']} {hardware['gpu_name'] or ''} vram {hardware['vram_gb']} GB, amp {amp}")
    print(f"profile: {profile['name']} {profile['model']} batch {profile['batch_size']}x{profile['grad_accum']}")
    print("=" * 72)

    (out / "environment.json").write_text(json.dumps(hardware, indent=2))

    data_dir = Path(args.data_dir or f"data/tinystories_v{VOCAB_SIZE}")
    if args.dry_run:
        meta = {"train_stories": args.stories, "train_tokens": 0, "chars_per_token": 0.0, "license": "CDLA-Sharing-1.0"}
    else:
        meta = ensure_corpus(Path(args.raw_dir), data_dir, VOCAB_SIZE, args.stories, args.valid_stories)
        print(f"corpus: {meta['train_stories']:,} train stories, {meta['train_tokens']:,} tokens, "
              f"{meta['chars_per_token']:.2f} chars/token, license {meta['license']}")

    tps = probe_throughput(hardware["device"], amp, BLOCK_SIZE, VOCAB_SIZE, profile)
    budget = int(tps * args.minutes * 60)
    if meta["train_tokens"]:
        budget = min(budget, int(meta["train_tokens"] * 0.95))
    budget = min(budget, profile["token_cap"])
    budget = max(budget, 1_000_000)
    plan = {
        "hardware": hardware,
        "profile": profile,
        "amp": amp,
        "probe_tokens_per_sec": round(tps, 1),
        "main_tokens": budget,
        "target_minutes": args.minutes,
        "estimated_minutes": round(budget / tps / 60, 1),
        "block_size": BLOCK_SIZE,
        "vocab_size": VOCAB_SIZE,
        "corpus": meta,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    print(f"probe: {tps:,.0f} tokens/s -> main run {budget:,} tokens, about {budget / tps / 60:.0f} minutes")
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    model_cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, **profile["model"])
    run_cfg = TrainConfig(
        data_dir=str(data_dir),
        out_dir=str(out / "main"),
        batch_size=profile["batch_size"],
        grad_accum=profile["grad_accum"],
        max_tokens=budget,
        lr=1e-3,
        min_lr_ratio=0.1,
        warmup_steps=min(200, max(20, budget // (profile["batch_size"] * profile["grad_accum"] * BLOCK_SIZE) // 20)),
        weight_decay=0.1,
        grad_clip=1.0,
        schedule="cosine",
        amp=amp,
        eval_interval_steps=100,
        eval_batches=32,
        log_interval_steps=10,
        seed=args.seed,
        device=hardware["device"],
        threads=1 if hardware["device"] == "cpu" else 4,
    )
    summary = run_one("main", model_cfg, run_cfg)
    print(f"main run finished: {summary['tokens_seen']:,} tokens, best val loss {summary['best_val_loss']:.4f}")

    if not args.skip_eval:
        evaluation = evaluate_checkpoint(out / "main", data_dir, out / "eval" / "main_eval.json")
        print(f"held-out loss {evaluation['held_out']['loss']:.4f} "
              f"ppl {evaluation['held_out']['perplexity']:.2f} "
              f"cloze {evaluation['cloze']['top1_accuracy']:.3f} "
              f"(chance {evaluation['cloze']['chance_accuracy']:.2f}, "
              f"unigram {evaluation['cloze']['unigram_baseline_accuracy']:.3f})")

    failures = []
    ablation_runs = []
    if not args.skip_ablations:
        abl_tokens = int(min(budget // 5, tps * args.ablation_minutes * 60 / 12))
        abl_tokens = max(1_000_000, abl_tokens)
        print(f"ablations: {abl_tokens:,} tokens per configuration, "
              f"about {12 * abl_tokens / tps / 60:.0f} minutes for 12 runs")
        for axis, variants in ABLATION_AXES.items():
            seeds = EXTRA_SEEDS.get(axis, [args.seed])
            for variant in variants:
                for seed in seeds:
                    tag = f"{axis}_{variant['name']}_s{seed}"
                    try:
                        abl_model = GPTConfig(vocab_size=VOCAB_SIZE, block_size=BLOCK_SIZE, **{**profile["model"], **variant.get("model", {})})
                        abl_run = TrainConfig(
                            data_dir=str(data_dir),
                            out_dir=str(out / "ablations" / tag),
                            batch_size=profile["batch_size"],
                            grad_accum=profile["grad_accum"],
                            max_tokens=abl_tokens,
                            lr=1e-3,
                            min_lr_ratio=0.1,
                            warmup_steps=min(100, max(10, abl_tokens // (profile["batch_size"] * profile["grad_accum"] * BLOCK_SIZE) // 10)),
                            weight_decay=0.1,
                            grad_clip=1.0,
                            schedule="cosine",
                            amp=amp,
                            eval_interval_steps=100,
                            eval_batches=16,
                            log_interval_steps=25,
                            seed=seed,
                            device=hardware["device"],
                            threads=1 if hardware["device"] == "cpu" else 4,
                        )
                        for key, value in variant.get("train", {}).items():
                            setattr(abl_run, key, value)
                        abl_summary = run_one(tag, abl_model, abl_run)
                        ev = evaluate_checkpoint(out / "ablations" / tag, data_dir, out / "ablations" / f"{tag}_eval.json", cloze_items=200)
                        row = {
                            "axis": axis,
                            "variant": variant["name"],
                            "seed": seed,
                            "n_params": abl_summary["n_params"],
                            "tokens_seen": abl_summary["tokens_seen"],
                            "val_loss": ev["held_out"]["loss"],
                            "bits_per_char": ev["held_out"]["bits_per_char"],
                            "cloze_top1": ev["cloze"]["top1_accuracy"],
                            "cloze_unigram": ev["cloze"]["unigram_baseline_accuracy"],
                            "wall_clock_seconds": abl_summary["wall_clock_seconds"],
                        }
                        ablation_runs.append(row)
                        print(f"[done] {tag}: val loss {row['val_loss']:.4f}, bits/char {row['bits_per_char']:.4f}")
                    except Exception as exc:  # one bad configuration must not stop the sweep
                        print(f"[FAIL] {tag}: {type(exc).__name__}: {exc}")
                        failures.append({"tag": tag, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
                    (out / "ablations").mkdir(parents=True, exist_ok=True)
                    (out / "ablations" / "ablations.json").write_text(json.dumps({"runs": ablation_runs, "failures": failures}, indent=2))
                    (out / "ablations" / "ablations.md").write_text(ablation_rows(ablation_runs))

    write_summary(out, plan, summary, failures, ablation_runs)
    print("=" * 72)
    print(f"done. everything is in {out}")
    print("=" * 72)


def write_summary(out: Path, plan: dict, main_summary: dict, failures: list, ablation_runs: list) -> None:
    """Write summary.md and the figures, reusing the report generator's summary."""
    from tinylm.plots import figures
    from write_report import summary_from_run

    try:
        (out / "summary.md").write_text(summary_from_run(out), encoding="utf-8")
    except Exception as exc:
        print(f"summary failed: {exc}")
    try:
        figures(out)
    except Exception as exc:
        print(f"plotting failed: {exc}")


if __name__ == "__main__":
    main()
