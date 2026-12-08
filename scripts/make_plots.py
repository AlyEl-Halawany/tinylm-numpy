"""Figures, all generated from the recorded logs and result files.

Nothing in this script invents a number: it reads runs/main/metrics.jsonl,
results/ablations.json and results/serving.json, and plots what is in them.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path("results")


def plot_loss_curves(run_dir: Path = Path("runs/main"), out: Path = RESULTS / "loss_curves.png") -> None:
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train = [(r["tokens"], r["train_loss"]) for r in rows if r.get("train_loss") is not None]
    val = [(r["tokens"], r["val_loss"]) for r in rows if r.get("val_loss") is not None]
    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        tx, ty = zip(*train)
        ax.plot(np.array(tx) / 1e6, ty, lw=1.0, alpha=0.55, label="training loss (per step)")
    if val:
        vx, vy = zip(*val)
        ax.plot(np.array(vx) / 1e6, vy, "o-", ms=3, lw=1.4, label="validation loss")
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross entropy (nats per token)")
    ax.set_title("tinylm: training and held-out loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_ablations(path: Path = RESULTS / "ablations.json", out: Path = RESULTS / "ablations.png") -> None:
    data = json.loads(path.read_text())
    axes = defaultdict(list)
    for row in data["runs"]:
        axes[row["axis"]].append(row)
    order = ["depth_width", "schedule", "vocab"]
    fig, panels = plt.subplots(1, len(order), figsize=(13, 4))
    titles = {
        "depth_width": "Depth vs width (equal params)",
        "schedule": "Learning rate schedule",
        "vocab": "Tokenizer vocabulary",
    }
    for ax, axis in zip(panels, order):
        rows = axes.get(axis, [])
        if not rows:
            ax.set_visible(False)
            continue
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["variant"]].append(row)
        names = list(grouped)
        key, ylabel = "bits_per_char", "bits per character (held out)"
        means = [float(np.mean([r[key] for r in grouped[n]])) for n in names]
        errs = [float(np.std([r[key] for r in grouped[n]])) for n in names]
        ax.bar(names, means, yerr=errs, capsize=4, color="#4c72b0")
        for i, m in enumerate(means):
            ax.text(i, m, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(titles[axis])
        ax.grid(axis="y", alpha=0.3)
        lo = min(means) - max(0.02, 3 * max(errs))
        ax.set_ylim(lo, max(means) + max(0.03, 3 * max(errs)))
    fig.suptitle(f"Ablations, {data.get('tokens_budget', 0):,} tokens per run, seed-averaged")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_serving(path: Path = RESULTS / "serving.json", out: Path = RESULTS / "serving.png") -> None:
    if not path.exists():
        return
    data = json.loads(path.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    if "batching" in data:
        rows = data["batching"]["rows"]
        conc = [r["concurrency"] for r in rows]
        ax1.plot(conc, [r["throughput_tokens_per_sec"] for r in rows], "o-", label="tokens/s")
        ax1.set_xlabel("concurrent requests")
        ax1.set_ylabel("generated tokens per second")
        ax1.set_title("Engine throughput vs concurrency")
        ax1.grid(alpha=0.3)
        ax1.legend()
    if "http" in data:
        rows = data["http"]["rows"]
        conc = [r["concurrency"] for r in rows]
        ax2.plot(conc, [r["p50_latency_ms"] for r in rows], "o-", label="p50")
        ax2.plot(conc, [r["p95_latency_ms"] for r in rows], "s-", label="p95")
        ax2.set_xlabel("concurrent clients")
        ax2.set_ylabel("request latency (ms)")
        ax2.set_title("HTTP latency vs concurrency")
        ax2.grid(alpha=0.3)
        ax2.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    plot_loss_curves()
    if (RESULTS / "ablations.json").exists():
        plot_ablations()
    plot_serving()
    print("wrote figures to results/")
