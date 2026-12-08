"""Figures for a run directory, plotted from the recorded numbers only."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def loss_curves(metrics_path: Path, out_path: Path) -> None:
    rows = _read_jsonl(metrics_path)
    train = [(r["tokens"], r["train_loss"]) for r in rows if r.get("train_loss") is not None]
    val = [(r["tokens"], r["val_loss"]) for r in rows if r.get("val_loss") is not None]
    if not train and not val:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    if train:
        tx, ty = zip(*train)
        ax.plot(np.array(tx) / 1e6, ty, lw=1.0, alpha=0.55, label="training loss")
    if val:
        vx, vy = zip(*val)
        ax.plot(np.array(vx) / 1e6, vy, "o-", ms=3, lw=1.4, label="held-out loss")
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross entropy (nats per token)")
    ax.set_title("Training and held-out loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def ablation_bars(ablations_path: Path, out_path: Path) -> None:
    if not ablations_path.exists():
        return
    data = json.loads(ablations_path.read_text())
    runs = data.get("runs", [])
    if not runs:
        return
    axes = defaultdict(list)
    for row in runs:
        axes[row["axis"]].append(row)
    names = [a for a in ("depth_width", "schedule", "vocab") if a in axes]
    fig, panels = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    if len(names) == 1:
        panels = [panels]
    for ax, axis in zip(panels, names):
        grouped = defaultdict(list)
        for row in axes[axis]:
            grouped[row["variant"]].append(row["bits_per_char"])
        labels = list(grouped)
        means = [float(np.mean(grouped[k])) for k in labels]
        errs = [float(np.std(grouped[k])) if len(grouped[k]) > 1 else 0.0 for k in labels]
        # Points rather than bars: the differences between variants are small, and
        # a bar chart on a zoomed axis overstates them. A dot plot with the value
        # written next to each point does not imply a baseline at zero.
        positions = range(len(labels))
        ax.errorbar(positions, means, yerr=errs, fmt="o", ms=7, capsize=5, color="#4c72b0")
        for i, mean in enumerate(means):
            ax.annotate(f"{mean:.3f}", (i, mean), textcoords="offset points", xytext=(9, 0), fontsize=8, va="center")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(labels) - 0.2)
        ax.set_ylabel("bits per character (held out)")
        ax.set_title(axis)
        ax.grid(axis="y", alpha=0.3)
        span = max(means) - min(means)
        pad = max(0.01, span * 0.35)
        ax.set_ylim(min(means) - pad, max(means) + pad)
    fig.suptitle("Ablations at a fixed token budget")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def serving_plot(serving_path: Path, out_path: Path) -> None:
    if not serving_path.exists():
        return
    data = json.loads(serving_path.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    if "batching" in data:
        rows = data["batching"]["rows"]
        left.plot([r["concurrency"] for r in rows], [r["throughput_tokens_per_sec"] for r in rows], "o-")
        left.set_xlabel("concurrent requests")
        left.set_ylabel("generated tokens per second")
        left.set_title("Engine throughput vs batch")
        left.grid(alpha=0.3)
    if "http" in data:
        rows = data["http"]["rows"]
        right.plot([r["concurrency"] for r in rows], [r["p50_latency_ms"] for r in rows], "o-", label="p50")
        right.plot([r["concurrency"] for r in rows], [r["p95_latency_ms"] for r in rows], "s-", label="p95")
        right.set_xlabel("concurrent clients")
        right.set_ylabel("request latency (ms)")
        right.set_title("HTTP latency vs concurrency")
        right.grid(alpha=0.3)
        right.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def figures(run_dir: str | Path) -> None:
    """Write every figure a run directory can support."""
    run_dir = Path(run_dir)
    figs = run_dir / "figures"
    loss_curves(run_dir / "main" / "metrics.jsonl", figs / "loss_curves.png")
    ablation_bars(run_dir / "ablations" / "ablations.json", figs / "ablations.png")
    serving_plot(run_dir / "serving.json", figs / "serving.png")
