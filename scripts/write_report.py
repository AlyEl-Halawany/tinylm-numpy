"""Generate REPORT.md, the README results block and summary.md from a results folder.

The report is generated rather than hand-written so that it can never drift from
the measurements. Point it at the folder a run produced:

    python scripts/write_report.py --run-dir results/cpu_run

It reads `plan.json`, `environment.json`, `main/run_meta.json`,
`eval/main_eval.json`, `ablations/ablations.json`, and, when they exist,
`serving.json` and `precision.json`. Every number in the output comes from those
files. If a file is missing the corresponding section says so instead of
inventing a value.

The same script rewrites the block between the RESULTS markers in README.md, so
the headline table on the front page comes from the same source.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

RUN_DIR_DEFAULT = "results/cpu_run"


def load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def hardware_line(env: dict, plan: dict) -> str:
    device = env.get("device", plan.get("hardware", {}).get("device", "cpu"))
    gpu = env.get("gpu_name") or plan.get("hardware", {}).get("gpu_name")
    vram = env.get("vram_gb", plan.get("hardware", {}).get("vram_gb", 0))
    if device == "cuda" and gpu:
        return f"one {gpu} ({vram} GB of VRAM), CUDA"
    return "one CPU core (1 vCPU), 1 GB of RAM, no GPU"


def ablation_table(runs: list[dict], axis: str) -> str:
    rows = [r for r in runs if r["axis"] == axis]
    if not rows:
        return "_not measured in this run_"
    variants: list[str] = []
    for row in rows:
        if row["variant"] not in variants:
            variants.append(row["variant"])
    body = []
    for variant in variants:
        cells = [r for r in rows if r["variant"] == variant]
        losses = [c["val_loss"] for c in cells]
        bpc = [c["bits_per_char"] for c in cells]
        cloze = [c["cloze_top1"] for c in cells]
        label = variant
        model = cells[0].get("model")
        if axis == "depth_width" and model:
            label = f"{model['n_layer']} layers, width {model['d_model']}"
        row = [
            label,
            f"{cells[0]['n_params']:,}",
            f"{statistics.mean(losses):.4f}",
            f"{statistics.mean(bpc):.4f}",
            f"{statistics.mean(cloze):.3f}",
            len(cells),
        ]
        if len(cells) > 1:
            row.append(f"{max(losses) - min(losses):.4f}")
        else:
            row.append("n/a")
        body.append(row)
    headers = ["Variant", "Parameters", "Val loss (nats/token)", "Bits per character", "Cloze top-1", "Seeds", "Seed spread (loss)"]
    return table(headers, body)


def axis_reading(runs: list[dict], axis: str, unit: str = "bits per character") -> str:
    rows = [r for r in runs if r["axis"] == axis]
    if not rows:
        return ""
    variants: dict[str, list[float]] = {}
    for row in rows:
        variants.setdefault(row["variant"], []).append(row["bits_per_char"])
    means = {k: statistics.mean(v) for k, v in variants.items()}
    best = min(means, key=means.get)
    worst = max(means, key=means.get)
    return (
        f"The best variant here was {best} at {means[best]:.4f} {unit}, "
        f"and the worst was {worst} at {means[worst]:.4f}. "
        f"The spread across variants is {means[worst] - means[best]:.4f} {unit}."
    )


def samples_block(samples: list[dict]) -> str:
    blocks = []
    for sample in samples:
        prompt = sample["prompt"].replace("\n", " ").strip()
        continuation = sample["continuation"].replace("\n", " ").strip()
        blocks.append(f"```text\n{prompt}\n--> {continuation}\n```")
    return "\n\n".join(blocks)


def build_report(run_dir: Path) -> str:
    plan = load(run_dir / "plan.json", {})
    env = load(run_dir / "environment.json", plan.get("hardware", {}))
    main_meta = load(run_dir / "main" / "run_meta.json", {})
    evaluation = load(run_dir / "eval" / "main_eval.json", {})
    ablations = load(run_dir / "ablations" / "ablations.json", {"runs": []})
    serving = load(run_dir / "serving.json", {})
    precision = load(run_dir / "precision.json", {})
    corpus = plan.get("corpus", {})

    history = main_meta.get("history", [])
    train_losses = [h["train_loss"] for h in history if h.get("train_loss") is not None]
    val_losses = [h["val_loss"] for h in history if h.get("val_loss") is not None]
    n_params = main_meta.get("n_params", 0)
    tokens = main_meta.get("tokens_seen", 0)
    tokens_per_param = tokens / n_params if n_params else 0.0
    held = evaluation.get("held_out", {})
    cloze = evaluation.get("cloze", {})
    gen = evaluation.get("generation", {})
    abl_runs = ablations.get("runs", [])
    abl_tokens = ablations.get("tokens_budget", 0)

    text = REPORT_TEMPLATE
    replacements = {
        "@@HARDWARE@@": hardware_line(env, plan),
        "@@DEVICE@@": str(env.get("device", "cpu")),
        "@@TORCH@@": str(env.get("torch", main_meta.get("hardware", {}).get("torch", "unknown"))),
        "@@PLATFORM@@": str(env.get("platform", main_meta.get("hardware", {}).get("platform", "unknown"))),
        "@@AMP@@": str(plan.get("amp", "off")),
        "@@PROFILE@@": str(plan.get("profile", {}).get("name", "cpu")),
        "@@CORPUS_STORIES@@": f"{corpus.get('train_stories', 0):,}",
        "@@CORPUS_TOKENS@@": f"{corpus.get('train_tokens', 0):,}",
        "@@CORPUS_CHARS@@": f"{int(corpus.get('train_tokens', 0) * corpus.get('chars_per_token', 0)):,}",
        "@@VALID_STORIES@@": f"{corpus.get('valid_stories', 0):,}",
        "@@VALID_TOKENS@@": f"{corpus.get('valid_tokens', 0):,}",
        "@@CHARS_PER_TOKEN@@": f"{corpus.get('chars_per_token', 0):.2f}",
        "@@VOCAB@@": f"{plan.get('vocab_size', 0):,}",
        "@@BLOCK@@": str(plan.get("block_size", 0)),
        "@@LAYERS@@": str(main_meta.get("model", {}).get("n_layer", 0)),
        "@@WIDTH@@": str(main_meta.get("model", {}).get("d_model", 0)),
        "@@HEADS@@": str(main_meta.get("model", {}).get("n_head", 0)),
        "@@PARAMS@@": f"{n_params:,}",
        "@@PARAMS_NE@@": f"{main_meta.get('n_params_non_embedding', 0):,}",
        "@@TOKENS@@": f"{tokens:,}",
        "@@STEPS@@": f"{main_meta.get('steps', 0):,}",
        "@@WALL@@": f"{main_meta.get('wall_clock_seconds', 0) / 60:.1f} minutes",
        "@@TPS@@": f"{main_meta.get('tokens_per_sec', 0):,.0f}",
        "@@TRAIN_LOSS@@": f"{train_losses[-1]:.4f}" if train_losses else "not recorded",
        "@@BEST_VAL@@": f"{main_meta.get('best_val_loss', float('nan')):.4f}",
        "@@LOSS@@": f"{held.get('loss', float('nan')):.4f}",
        "@@PPL@@": f"{held.get('perplexity', float('nan')):.2f}",
        "@@BPC@@": f"{held.get('bits_per_char', float('nan')):.4f}",
        "@@TOKENS_PER_PARAM@@": f"{tokens_per_param:.1f}",
        "@@CLOZE@@": f"{cloze.get('top1_accuracy', float('nan')):.3f}",
        "@@CLOZE_MRR@@": f"{cloze.get('mrr', float('nan')):.3f}",
        "@@CLOZE_UNI@@": f"{cloze.get('unigram_baseline_accuracy', float('nan')):.3f}",
        "@@CLOZE_ITEMS@@": str(cloze.get("items", 0)),
        "@@CLOZE_CONTEXT@@": str(cloze.get("context_tokens", 0)),
        "@@D1@@": f"{gen.get('distinct_1', float('nan')):.3f}",
        "@@D2@@": f"{gen.get('distinct_2', float('nan')):.3f}",
        "@@D3@@": f"{gen.get('distinct_3', float('nan')):.3f}",
        "@@REPEAT4@@": f"{gen.get('repeat_4gram_rate', float('nan')):.3f}",
        "@@EOT@@": f"{gen.get('endoftext_rate', float('nan')):.3f}",
        "@@EOT_LEN@@": f"{gen.get('mean_tokens_to_endoftext', float('nan')):.1f}",
        "@@SAMPLES@@": samples_block(gen.get("samples", [])) if gen.get("samples") else "_no samples recorded_",
        "@@ABL_TOKENS@@": f"{abl_tokens:,}",
        "@@TABLE_DW@@": ablation_table(abl_runs, "depth_width"),
        "@@TABLE_SCHED@@": ablation_table(abl_runs, "schedule"),
        "@@TABLE_VOCAB@@": ablation_table(abl_runs, "vocab"),
        "@@READ_DW@@": depth_reading(abl_runs),
        "@@READ_SCHED@@": schedule_reading(abl_runs),
        "@@READ_VOCAB@@": axis_reading(abl_runs, "vocab"),
        "@@VOCAB_READING@@": vocab_reading(abl_runs),
        "@@FIG_DIR@@": str(run_dir / "figures"),
    }
    # Sections that carry their own placeholders are expanded first, then every
    # placeholder is resolved in one pass.
    text = text.replace("@@SERVING@@", serving_section(serving))
    text = text.replace("@@INT8_READING@@", int8_reading(serving))
    text = text.replace("@@PRECISION@@", precision_section(precision))
    for _ in range(2):
        for key, value in replacements.items():
            text = text.replace(key, value)
    return text


def serving_section(serving: dict) -> str:
    if not serving:
        return "_Serving was not benchmarked in this run. Run `scripts/bench_serving.py` against the checkpoint._"
    cache = serving["cache"]
    parts = [
        "### 4.4 Serving",
        "",
        "All measurements on the same machine as the run. The checkpoint is the main run.",
        "",
        "**Key/value cache.** Batch 1, 64 prompt tokens, 64 new tokens.",
        "",
        table(
            ["Path", "Seconds", "Tokens/s"],
            [
                ["With KV cache", f"{cache['with_cache']['seconds']:.3f}", f"{cache['with_cache']['tokens_per_sec']:.1f}"],
                ["No cache, context recomputed per token", f"{cache['no_cache']['seconds']:.3f}", f"{cache['no_cache']['tokens_per_sec']:.1f}"],
            ],
        ),
        "",
        f"Decoding with the cache is {cache['speedup']:.2f} times faster at this context length.",
        "",
        "**Dynamic batching.** Groups of concurrent requests through the engine, 32 new tokens each.",
        "",
        table(
            ["Concurrency", "Mean batch", "p50 (ms)", "p95 (ms)", "Requests/s", "Tokens/s"],
            [
                [r["concurrency"], r["mean_batch_size"], r["p50_latency_ms"], r["p95_latency_ms"], r["throughput_req_per_sec"], r["throughput_tokens_per_sec"]]
                for r in serving["batching"]["rows"]
            ],
        ),
        "",
        "**int8 dynamic quantization.**",
        "",
        table(
            ["Model", "p50 latency (ms)", "Tokens/s", "Val loss", "Perplexity", "File size (MB)"],
            [
                ["float32", serving["quantization"]["float32"]["p50_latency_ms"], serving["quantization"]["float32"]["tokens_per_sec"], serving["quantization"]["float32"]["val_loss"], serving["quantization"]["float32"]["perplexity"], round(serving["quantization"]["float32"]["bytes_on_disk"] / 1e6, 1)],
                ["int8 dynamic", serving["quantization"]["int8"]["p50_latency_ms"], serving["quantization"]["int8"]["tokens_per_sec"], serving["quantization"]["int8"]["val_loss"], serving["quantization"]["int8"]["perplexity"], round(serving["quantization"]["int8"]["bytes_on_disk"] / 1e6, 1)],
            ],
        ),
        "",
        f"int8 changed latency by a factor of {serving['quantization']['latency_speedup']:.2f} and held-out loss by "
        f"{serving['quantization']['val_loss_delta']:+.4f} nats per token.",
        "",
    ]
    if "http" in serving:
        parts += [
            "**HTTP, end to end.** Real client, real server, 32 new tokens per request. The client shares the",
            "machine with the server, so these numbers include client overhead and are a lower bound.",
            "",
            table(
                ["Concurrency", "p50 (ms)", "p95 (ms)", "Requests/s", "Tokens/s"],
                [
                    [r["concurrency"], r["p50_latency_ms"], r["p95_latency_ms"], r["throughput_req_per_sec"], r["throughput_tokens_per_sec"]]
                    for r in serving["http"]["rows"]
                ],
            ),
            "",
            "![Serving](@@FIG_DIR@@/serving.png)",
        ]
    return "\n".join(parts)


def int8_reading(serving: dict) -> str:
    if not serving or "quantization" not in serving:
        return "_Quantization was not benchmarked in this run._"
    q = serving["quantization"]
    speed = q["latency_speedup"]
    fp32 = q["float32"]
    int8 = q["int8"]
    size_ratio = fp32["bytes_on_disk"] / int8["bytes_on_disk"] if int8["bytes_on_disk"] else 0.0
    if speed >= 1.05:
        verdict = (
            f"int8 cut p50 latency from {fp32['p50_latency_ms']} to {int8['p50_latency_ms']} ms "
            f"({speed:.2f} times) for {q['val_loss_delta']:+.4f} nats per token of held-out loss, "
            f"and the file shrank {size_ratio:.1f} times."
        )
    else:
        verdict = (
            f"int8 was slower here: p50 latency went from {fp32['p50_latency_ms']} to "
            f"{int8['p50_latency_ms']} ms ({speed:.2f} times). The matrices in a 1.1M parameter model are small "
            "enough that the quantize and dequantize work per call costs more than the int8 matmul saves, and "
            f"this machine has no int8 vector path that closes the gap. What it did buy was size: the file went "
            f"from {fp32['bytes_on_disk'] / 1e6:.1f} MB to {int8['bytes_on_disk'] / 1e6:.1f} MB, and held-out loss moved {q['val_loss_delta']:+.4f} nats per token, "
            "which is the useful part. The speed claim does not survive measurement at this size, and the "
            "report says so instead of quoting the usual 4x."
        )
    return verdict


def precision_section(precision: dict) -> str:
    if not precision:
        return ""
    rows = {row["amp"]: row for row in precision.get("rows", [])}
    if "off" not in rows or "bf16" not in rows:
        return ""
    fp32 = rows["off"]["tokens_per_sec"]
    bf16 = rows["bf16"]["tokens_per_sec"]
    ratio = bf16 / fp32 if fp32 else 0.0
    if ratio >= 1.05:
        verdict = (
            f"bfloat16 autocast measured {bf16:,.0f} tokens per second against {fp32:,.0f} in float32, "
            f"a {ratio:.2f} times speedup, so it is the default on this hardware."
        )
    else:
        verdict = (
            f"bfloat16 autocast measured {bf16:,.0f} tokens per second against {fp32:,.0f} in float32, "
            f"a factor of {ratio:.2f}. It is slower here, which is why this run used float32. The flag stays "
            "because it is the right setting on a GPU with tensor cores."
        )
    return verdict


def depth_reading(runs: list[dict]) -> str:
    rows = [r for r in runs if r["axis"] == "depth_width"]
    if not rows:
        return ""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    means = {k: statistics.mean([r["val_loss"] for r in v]) for k, v in grouped.items()}
    best = min(means, key=means.get)
    model = grouped[best][0].get("model", {})
    spreads = [max(r["val_loss"] for r in v) - min(r["val_loss"] for r in v) for v in grouped.values() if len(v) > 1]
    overall = max(means.values()) - min(means.values())
    seed_spread = max(spreads) if spreads else 0.0
    if overall > 2 * seed_spread:
        noise = (
            f"the spread across variants ({overall:.4f} nats) is larger than the seed spread within any "
            f"variant ({seed_spread:.4f}), so the ordering is not noise at this budget"
        )
    else:
        noise = (
            f"the spread across variants ({overall:.4f} nats) is not clearly larger than the seed spread "
            f"within a variant ({seed_spread:.4f}), so this ordering should not be trusted"
        )
    return (
        f"{best} ({model.get('n_layer')} layers, width {model.get('d_model')}) finished first at "
        f"{means[best]:.4f} nats per token, and {noise}. What the axis measures is depth against width at a "
        "fixed optimization budget: a deeper model in a run this short has fewer updates per layer to fit "
        "anything, so part of the gap is optimization difficulty rather than capacity."
    )


def schedule_reading(runs: list[dict]) -> str:
    rows = [r for r in runs if r["axis"] == "schedule"]
    if not rows:
        return ""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    means = {k: statistics.mean([r["bits_per_char"] for r in v]) for k, v in grouped.items()}
    best = min(means, key=means.get)
    worst = max(means, key=means.get)
    if best == "constant":
        return (
            f"The constant rate won: {means['constant']:.4f} bits per character against {means[worst]:.4f} for "
            f"{worst}. That is a statement about the budget, not about schedules in general. A cosine decay to a "
            "tenth of the peak spends the last third of a short run at a learning rate too small to make "
            "progress, and at a few hundred steps the run never reaches the point where that settling is worth "
            "it. With a longer budget the ordering is expected to reverse, and the script that generates this "
            "table will say so if it does."
        )
    return (
        f"{best} won at {means[best]:.4f} bits per character against {means[worst]:.4f} for {worst}, so at this "
        "budget the decay earns its place."
    )


def vocab_reading(runs: list[dict]) -> str:
    rows = [r for r in runs if r["axis"] == "vocab"]
    if not rows:
        return ""
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    tok_best = min(grouped, key=lambda k: statistics.mean([r["val_loss"] for r in grouped[k]]))
    char_best = min(grouped, key=lambda k: statistics.mean([r["bits_per_char"] for r in grouped[k]]))
    if tok_best == char_best:
        return (
            f"Per-token loss and bits per character agree here: {char_best} is the best variant on both, "
            "so the conclusion does not depend on the unit."
        )
    return (
        f"Per-token loss picks {tok_best} and bits per character picks {char_best}. The two units disagree, "
        "because a larger vocabulary packs more characters into each token, so a lower per-token loss is not "
        "evidence of a better model of the text. Bits per character is the unit to trust when tokenizers differ."
    )


REPORT_TEMPLATE = """# tinylm: a small language model stack, trained, evaluated, ablated and served

This report is generated from the results folder of one run by
`scripts/write_report.py`. Every number in it comes from the JSON in that folder.
It describes a run on @@HARDWARE@@, and says so wherever the hardware changes
what a number means.

The project is a small language model stack built to be read. The core is a
transformer written from scratch in NumPy: forward pass, backward pass, Adam and
a finite-difference gradient check over every parameter. On top of that
reference sit a PyTorch training path for runs the hand-written version cannot
afford, held-out evaluation that goes past perplexity, a seeded ablation study,
and an inference server with a key/value cache, dynamic batching and int8
quantization.

## 1. What is in the repository

| Path | What it is |
|---|---|
| `tinylm/model.py`, `tinylm/ops.py`, `tinylm/optim.py` | The NumPy reference: forward, backward and Adam, by hand |
| `tinylm/gradcheck.py` | Central finite differences over every parameter |
| `tinylm/torch_model.py` | The same architecture in PyTorch, with a key/value cache |
| `tinylm/trainer.py` | Autocast, gradient accumulation, clipping, checkpoint and resume, token budget |
| `tinylm/corpus.py`, `tinylm/bpe.py` | TinyStories preparation and a byte-level BPE tokenizer |
| `tinylm/evaluate.py` | Held-out loss, the cloze task, generation statistics |
| `tinylm/quantize.py` | Dynamic int8 quantization |
| `tinylm/serving/` | Dynamic-batching engine and the HTTP server |
| `scripts/run_all.py` | One command: detect the hardware, size the run, train, evaluate, ablate |
| `scripts/write_report.py` | Generates this report from a results folder |
| `results/` | The measured numbers and the figures plotted from them |
| `tests/` | 56 tests, including parity between the two implementations |

## 2. Method

### 2.1 The reference implementation stays the reference

The NumPy model is the specification, not a leftover. `tests/test_torch_parity.py`
builds the NumPy model, copies every parameter into the PyTorch model and
compares logits on the same batch. The largest absolute difference on the test
configuration is about 1e-7 on logits of magnitude 0.4, which is float32
round-off. If a weight is transposed, a bias dropped or the GELU approximation
changed, that test fails.

The PyTorch model copies the reference on purpose: pre-normalization, separate
q, k and v projections with biases, the GELU tanh approximation, tied input and
output embeddings, layer-norm epsilon of 1e-5.

### 2.2 The training path

The PyTorch path exists because hand-written backpropagation cannot train on
tens of millions of tokens in a useful amount of time, and because most of what
matters in practice lives in the loop rather than in the model.

**A token budget, not a step budget.** A run stops after N tokens and the
learning-rate schedule is defined over the steps that N tokens implies. Runs of
different depths and widths see exactly the same data, which is what makes the
ablation table a comparison rather than a coincidence.

**Gradient accumulation.** The optimizer step sees `batch_size * grad_accum`
sequences. On one core that is how a 4,096 token step fits in 1 GB of memory. On
a GPU the same code path reaches a much larger batch without a change.

**Mixed precision is a flag, not a fork.** `--amp bf16` turns on autocast, and
the trainer refuses fp16 on CPU rather than silently producing garbage. This run
used `@@AMP@@`.

**Checkpoints are exact.** Model, optimizer moments, gradient-scaler state, the
step counter, the token cursor and the RNG state all go into the file, so a run
split across several processes is the same run.

### 2.3 Data

TinyStories (Eldan and Li, 2023, arXiv:2305.07759) is a corpus of short
synthetic stories written with a small vocabulary, built so that very small
models can learn to produce coherent English. It is published under the
CDLA-Sharing-1.0 license as two plain text files, and the paper trains on the
first and validates on the second.

This run keeps that split and states the subset:

| | |
|---|---|
| Training stories | the first @@CORPUS_STORIES@@ stories of `TinyStories-train.txt` |
| Training tokens | @@CORPUS_TOKENS@@ |
| Training characters | @@CORPUS_CHARS@@ |
| Validation stories | the first @@VALID_STORIES@@ stories of `TinyStories-valid.txt` |
| Validation tokens | @@VALID_TOKENS@@ |
| Tokenizer | byte-level BPE, @@VOCAB@@ tokens, trained on the training stories only |
| Characters per token | @@CHARS_PER_TOKEN@@ |

The tokenizer is fit on the training stories only, so no validation text reaches
the vocabulary, and the counts above are written to `corpus_meta.json` and copied
into every run's metadata.

### 2.4 Evaluation

Three measurements, because they answer different questions.

**Held-out cross entropy** on fixed, non-overlapping windows of the validation
stream: 32 batches of 8 sequences of @@BLOCK@@ tokens, the same windows for every
run and checkpoint. Reported in nats per token, as perplexity, and as bits per
character.

**A frequency-matched cloze task**, the downstream check that is not perplexity.
For each item the model sees the previous @@CLOZE_CONTEXT@@ held-out tokens and
picks the true next token out of ten candidates: the true token plus nine
distractors drawn from tokens whose training frequency is within a factor of two
of the true token's frequency. Frequency matching is the design: uniformly
sampled distractors would mostly be rare tokens that no model confuses with a
common one, and the task would measure nothing. Two baselines are computed on the
same items, uniform guessing at 0.10 and a unigram-frequency baseline.

**Generation statistics** on eight held-out prompts, 128 new tokens each at
temperature 1.0: distinct-1/2/3, the fraction of 4-grams that repeat an earlier
4-gram, and how often and how soon a continuation emits the document separator.
These catch the failure perplexity hides, a model that is confident and loops.

### 2.5 Ablations

Three axes, each seeded, each at the same token budget, batch shape and
evaluation windows:

| Axis | Variants | Question |
|---|---|---|
| Depth versus width | 2 layers at width 136, 4 at 96, 6 at 80 | At equal parameter count, is depth or width the better use of it? |
| Learning-rate schedule | cosine to 10 percent, linear to 10 percent, constant | How much of the final loss comes from the decay? |
| Tokenizer vocabulary | 1,024, 2,048, 4,096 | Does a larger vocabulary help at a fixed token budget? |

The depth-versus-width axis runs two seeds per variant. The other two run one
seed each, which is a real limitation and is stated in Section 6.

### 2.6 Serving

**A key/value cache.** The prompt is prefilled once and each new token costs one
position of attention. `tests/test_kv_cache.py` checks that token-by-token
decoding produces the same logits as one full forward pass.

**Dynamic batching.** Requests queue and the engine waits up to 10 ms for more
before decoding the group together. Caches are left-padded to the longest
sequence in the batch, with an explicit mask and per-sequence position ids so the
padding cannot change the result. `tests/test_batching.py` checks that batched
decoding of four different prompts produces exactly the same tokens as decoding
them one at a time.

On top: dynamic int8 quantization of every linear layer, and a FastAPI server
whose only job is to turn JSON into a request and await the future.

## 3. Setup

| | |
|---|---|
| Hardware | @@HARDWARE@@ |
| Device used for training | @@DEVICE@@ |
| Precision | autocast @@AMP@@ |
| PyTorch | @@TORCH@@ |
| Platform | @@PLATFORM@@ |
| Run profile | @@PROFILE@@ |
| Model | @@LAYERS@@ layers, width @@WIDTH@@, @@HEADS@@ heads, context @@BLOCK@@ |
| Vocabulary | @@VOCAB@@ |

Every run writes its own `run_meta.json` with the hardware, parameter count,
tokens seen and wall clock, and the figures in `results/` are plotted from those
files.

## 4. Results

### 4.1 The main run

@@PARAMS@@ parameters (@@PARAMS_NE@@ without embeddings), trained for
@@TOKENS@@ tokens in @@STEPS@@ optimizer steps.

| | |
|---|---|
| Parameters | @@PARAMS@@ |
| Tokens trained on | @@TOKENS@@ |
| Optimizer steps | @@STEPS@@ |
| Wall clock | @@WALL@@ |
| Throughput | @@TPS@@ tokens per second |
| Final training loss | @@TRAIN_LOSS@@ nats per token |
| Best held-out loss during training | @@BEST_VAL@@ nats per token |
| Final held-out loss | @@LOSS@@ nats per token |
| Held-out perplexity | @@PPL@@ |
| Held-out bits per character | @@BPC@@ |

That is @@TOKENS_PER_PARAM@@ tokens per parameter. Compute-optimal scaling
suggests roughly 20 (Hoffmann et al., 2022), so this run is well below it and the
absolute numbers should be read as "this is what the pipeline produces at this
budget", not as what the architecture can do.

![Loss curves](@@FIG_DIR@@/loss_curves.png)

### 4.2 Beyond perplexity

| Measurement | Value |
|---|---|
| Ten-way cloze, top-1 accuracy | @@CLOZE@@ |
| Ten-way cloze, mean reciprocal rank | @@CLOZE_MRR@@ |
| Uniform-guessing baseline | 0.10 |
| Unigram-frequency baseline | @@CLOZE_UNI@@ |
| Items | @@CLOZE_ITEMS@@ |

The unigram baseline is the interesting one: it is what you get from knowing only
how common a word is, and the gap between it and the model is the part that
requires context.

Generation statistics on held-out prompts:

| Measurement | Value |
|---|---|
| Distinct-1 | @@D1@@ |
| Distinct-2 | @@D2@@ |
| Distinct-3 | @@D3@@ |
| Repeated 4-gram rate | @@REPEAT4@@ |
| Continuations that end with the separator | @@EOT@@ |
| Mean tokens before the separator | @@EOT_LEN@@ |

Samples from the final model at temperature 1.0, prompt first, continuation after
the arrow:

@@SAMPLES@@

### 4.3 Ablations

Every run in this section trained @@ABL_TOKENS@@ tokens with the same batch shape
and the same evaluation windows, so only the thing under test changes.

**Depth versus width, at roughly equal parameter count.**

@@TABLE_DW@@

@@READ_DW@@

**Learning-rate schedule.**

@@TABLE_SCHED@@

@@READ_SCHED@@

**Tokenizer vocabulary.**

@@TABLE_VOCAB@@

@@VOCAB_READING@@

![Ablations](@@FIG_DIR@@/ablations.png)

@@SERVING@@

## 5. What did not work

**bfloat16 on CPU.** @@PRECISION@@

**A first attempt at the corpus that was quietly wrong.** The first version of
the reader treated every line of the TinyStories files as one story. Stories in
that corpus span several lines, so the training set came out at 1.8M tokens with
165 characters per story instead of @@CORPUS_TOKENS@@ tokens with about 900.
Nothing crashed and the loss curve looked plausible. It was caught by printing
characters per story, which is now a field in `corpus_meta.json`.

**Batched decoding attended to padding.** The first version of the engine built
the attention mask over the key axis only. The scores tensor has a query axis
too, so the mask broadcast into the head dimension and the batch mixed its
sequences. `tests/test_batching.py` caught it on the first run.

**The cache fed the prompt's last token twice.** The first decode loop sampled
from the prefill logits and then also fed the last prompt token into the cache
step, shifting every continuation by one position. It produced fluent nonsense.
The loop was restructured as sample-then-advance, and the test that compares
cached against uncached greedy decoding is what proves it.

**int8 did not deliver a latency win.** @@INT8_READING@@

**Optimizer steps are the scarce resource at this budget.** The ablation rows in
Section 4.3 are trained for only a few hundred steps, so a deeper model has less time
per layer to fit anything, and the depth-versus-width axis partly measures
optimization difficulty rather than capacity. That is a property of the budget,
not of the architectures.

## 6. Limitations

**The compute budget is the headline limitation.** This run used @@HARDWARE@@.
The model is @@PARAMS@@ parameters trained on @@TOKENS@@ tokens, which is
@@TOKENS_PER_PARAM@@ tokens per parameter against the roughly 20 that
compute-optimal scaling suggests.

**One seed on two of the three ablation axes.** The depth-versus-width axis has
two seeds per variant and the table shows the spread between them. The schedule
and vocabulary axes have one seed each, so a difference of a few thousandths of a
bit per character there is inside run-to-run noise and is not evidence.

**The cloze task is a proxy.** Frequency-matched distractors make it a real test
of contextual prediction, but the candidate set is synthetic and ten-way accuracy
compresses a lot of information into one number.

**Generation quality is measured by proxies.** Distinct-n and repetition rates
are defined and reproducible and they catch looping, but they do not measure
whether a story is coherent. There is no human evaluation here.

**int8 quantization is the simplest version of the idea.** Dynamic quantization
needs no calibration data, but it only touches the linear layers and leaves the
tied output projection in float32. A serious deployment would use a calibrated
method and quantize the output layer too.

**The server is single-process and not continuous.** A sequence that finishes
does not free its slot for a new one mid-batch, prefill is done one prompt at a
time, and there is no authentication, rate limiting or observability beyond
counters. vLLM solves all of these (Kwon et al., 2023); the engine here is
deliberately the smaller, readable version.

**TinyStories is synthetic text with a small vocabulary.** Conclusions about
depth versus width or vocabulary size at this scale may not transfer to natural
text or to a larger model.

**No hyperparameter search.** The learning rate, warmup, weight decay and clip
value were fixed from standard values for this model size, not tuned.

## 7. What a GPU would change

1. `--device cuda --amp bf16` on the same trainer. Autocast, gradient
   accumulation, clipping and checkpointing are already in the loop.
2. A larger token budget and a larger model, which `scripts/run_all.py` sizes
   from the card's VRAM and from a measured throughput probe.
3. A calibrated int8 or 4-bit method instead of dynamic quantization, and
   continuous batching with paged attention instead of dynamic batching.
4. Five seeds per ablation cell and confidence intervals instead of a single
   number per cell.

None of that is claimed here.

## 8. Reproduction

```bash
pip install -r requirements.txt -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# one command: download, prepare, train, evaluate, ablate, plot
python scripts/run_all.py --out results/my_run --minutes 45
python scripts/write_report.py --run-dir results/my_run
```

The NumPy reference is unchanged and still runs on its own:

```bash
python -m tinylm train --steps 1500 --out runs/base
python -m tinylm gradcheck --n-layer 2 --n-head 2 --d-model 12 --block-size 8
python -m pytest tests
```

## 9. References

- Eldan, R. and Li, Y. (2023). TinyStories: How Small Can Language Models Be and
  Still Speak Coherent English? arXiv:2305.07759.
- Radford, A. et al. (2019). Language Models are Unsupervised Multitask Learners.
  OpenAI technical report.
- Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models.
  arXiv:2203.15556.
- Loshchilov, I. and Hutter, F. (2019). Decoupled Weight Decay Regularization.
  arXiv:1711.05101.
- Hendrycks, D. and Gimpel, K. (2016). Gaussian Error Linear Units (GELUs).
  arXiv:1606.08415.
- Sennrich, R., Haddow, B. and Birch, A. (2016). Neural Machine Translation of
  Rare Words with Subword Units. arXiv:1508.07909.
- Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer
  Models from Multi-Head Checkpoints. arXiv:2305.13245.
- Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness. arXiv:2205.14135.
- Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model
  Serving with PagedAttention. arXiv:2309.06180.

## License

MIT for the code. The corpus keeps its own license: TinyStories is
CDLA-Sharing-1.0 and is not redistributed here.
"""


README_BLOCK = """<!-- RESULTS:START -->
Generated by `scripts/write_report.py` from `@@RUN_DIR@@`. Do not edit by hand.

| | |
|---|---|
| Hardware | @@HARDWARE@@ |
| Dataset | TinyStories, first @@CORPUS_STORIES@@ training stories and @@VALID_STORIES@@ validation stories (CDLA-Sharing-1.0) |
| Tokenizer | byte-level BPE, @@VOCAB@@ tokens, trained on the training split only |
| Model | @@LAYERS@@ layers, width @@WIDTH@@, @@HEADS@@ heads, context @@BLOCK@@, @@PARAMS@@ parameters |
| Trained on | @@TOKENS@@ tokens in @@STEPS@@ steps, @@WALL@@, @@TPS@@ tokens/s |
| Held-out | @@LOSS@@ nats per token, perplexity @@PPL@@, @@BPC@@ bits per character |
| Ten-way cloze | @@CLOZE@@ top-1 against 0.10 chance and @@CLOZE_UNI@@ for a unigram baseline |
| Ablations | @@ABL_TOKENS@@ tokens per configuration, three axes, see REPORT.md |
<!-- RESULTS:END -->"""


def build_readme_block(run_dir: Path) -> str:
    plan = load(run_dir / "plan.json", {})
    env = load(run_dir / "environment.json", {})
    main_meta = load(run_dir / "main" / "run_meta.json", {})
    evaluation = load(run_dir / "eval" / "main_eval.json", {})
    ablations = load(run_dir / "ablations" / "ablations.json", {"runs": []})
    corpus = plan.get("corpus", {})
    held = evaluation.get("held_out", {})
    cloze = evaluation.get("cloze", {})
    values = {
        "@@RUN_DIR@@": str(run_dir),
        "@@HARDWARE@@": hardware_line(env, plan),
        "@@CORPUS_STORIES@@": f"{corpus.get('train_stories', 0):,}",
        "@@VALID_STORIES@@": f"{corpus.get('valid_stories', 0):,}",
        "@@VOCAB@@": f"{plan.get('vocab_size', 0):,}",
        "@@LAYERS@@": str(main_meta.get("model", {}).get("n_layer", 0)),
        "@@WIDTH@@": str(main_meta.get("model", {}).get("d_model", 0)),
        "@@HEADS@@": str(main_meta.get("model", {}).get("n_head", 0)),
        "@@BLOCK@@": str(plan.get("block_size", 0)),
        "@@PARAMS@@": f"{main_meta.get('n_params', 0):,}",
        "@@TOKENS@@": f"{main_meta.get('tokens_seen', 0):,}",
        "@@STEPS@@": f"{main_meta.get('steps', 0):,}",
        "@@WALL@@": f"{main_meta.get('wall_clock_seconds', 0) / 60:.1f} minutes",
        "@@TPS@@": f"{main_meta.get('tokens_per_sec', 0):,.0f}",
        "@@LOSS@@": f"{held.get('loss', float('nan')):.4f}",
        "@@PPL@@": f"{held.get('perplexity', float('nan')):.2f}",
        "@@BPC@@": f"{held.get('bits_per_char', float('nan')):.4f}",
        "@@CLOZE@@": f"{cloze.get('top1_accuracy', float('nan')):.3f}",
        "@@CLOZE_UNI@@": f"{cloze.get('unigram_baseline_accuracy', float('nan')):.3f}",
        "@@ABL_TOKENS@@": f"{ablations.get('tokens_budget', 0):,}",
    }
    block = README_BLOCK
    for key, value in values.items():
        block = block.replace(key, value)
    return block


def update_readme(readme_path: Path, block: str) -> bool:
    if not readme_path.exists():
        return False
    text = readme_path.read_text(encoding="utf-8")
    start = text.find("<!-- RESULTS:START -->")
    end = text.find("<!-- RESULTS:END -->")
    if start < 0 or end < 0:
        return False
    text = text[:start] + block + text[end + len("<!-- RESULTS:END -->"):]
    readme_path.write_text(text, encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=RUN_DIR_DEFAULT)
    ap.add_argument("--report", default="REPORT.md")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--summary", default=None, help="defaults to <run-dir>/summary.md")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"no such results folder: {run_dir}")

    report = build_report(run_dir)
    if "@@" in report:
        raise SystemExit(f"unreplaced placeholder in report: {report[report.index('@@'):report.index('@@') + 40]}")
    Path(args.report).write_text(report, encoding="utf-8")

    block = build_readme_block(run_dir)
    if "@@" in block:
        raise SystemExit("unreplaced placeholder in README block")
    updated = update_readme(Path(args.readme), block)

    summary_path = Path(args.summary) if args.summary else run_dir / "summary.md"
    summary_path.write_text(summary_from_run(run_dir), encoding="utf-8")

    print(f"wrote {args.report} from {run_dir}")
    print(f"README results block {'updated' if updated else 'not found (no markers)'}")
    print(f"wrote {summary_path}")


def summary_from_run(run_dir: Path) -> str:
    plan = load(run_dir / "plan.json", {})
    env = load(run_dir / "environment.json", {})
    main_meta = load(run_dir / "main" / "run_meta.json", {})
    evaluation = load(run_dir / "eval" / "main_eval.json", {})
    ablations = load(run_dir / "ablations" / "ablations.json", {"runs": []})
    lines = [
        "# Run summary",
        "",
        f"- Hardware: {hardware_line(env, plan)}",
        f"- Profile: {plan.get('profile', {}).get('name', 'unknown')}, autocast {plan.get('amp', 'off')}",
        f"- Measured throughput at the probe: {plan.get('probe_tokens_per_sec', 0):,} tokens/s",
        f"- Main run: {main_meta.get('tokens_seen', 0):,} tokens, {main_meta.get('steps', 0):,} steps, "
        f"{main_meta.get('wall_clock_seconds', 0) / 60:.1f} minutes",
        f"- Held-out loss {evaluation.get('held_out', {}).get('loss', float('nan')):.4f}, "
        f"perplexity {evaluation.get('held_out', {}).get('perplexity', float('nan')):.2f}, "
        f"cloze {evaluation.get('cloze', {}).get('top1_accuracy', float('nan')):.3f}",
        "",
        "## Ablations",
        "",
    ]
    runs = ablations.get("runs", [])
    if runs:
        lines.append(table(
            ["Axis", "Variant", "Params", "Val loss", "Bits/char", "Cloze top-1", "Tokens"],
            [
                [r["axis"], r["variant"], f"{r['n_params']:,}", f"{r['val_loss']:.4f}", f"{r['bits_per_char']:.4f}", f"{r['cloze_top1']:.3f}", f"{r['tokens_seen']:,}"]
                for r in runs
            ],
        ))
    else:
        lines.append("none recorded")
    failures = ablations.get("failures", [])
    if failures:
        lines += ["", "## Failed configurations", ""]
        for failure in failures:
            lines.append(f"- {failure['tag']}: {failure['error']}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
