"""Plot the training and validation loss curves from a run's metrics.json.

    python scripts/plot_curves.py runs/base/metrics.json results/loss_curve.png

Matplotlib is only needed for this script; training and tests do not use it.
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(metrics_path="runs/base/metrics.json", out_path="results/loss_curve.png"):
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
    history = metrics["history"]
    steps = [s for s, v in zip(history["step"], history["train_loss"]) if v == v]
    train = [v for v in history["train_loss"] if v == v]
    val = [v for s, v in zip(history["step"], history["val_loss"]) if s in steps]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    ax.plot(steps, train, label="train", color="#0b5fff", linewidth=1.6)
    ax.plot(steps, val, label="validation", color="#d1495b", linewidth=1.6)
    ax.set_xlabel("step")
    ax.set_ylabel("cross entropy (nats per character)")
    ax.set_title(f"tinylm, {metrics['n_params']:,} parameters, {metrics['steps']} steps")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
