"""Held-out evaluation: loss, a cloze task, and generation statistics.

Three measurements, because they answer different questions.

1. Held-out cross entropy and perplexity. Standard, cheap, and comparable
   across runs. Reported per token and per character, because a model with a
   larger vocabulary predicts fewer, harder tokens and per-token loss is not
   comparable across tokenizers while bits per character is.

2. A frequency-matched cloze task. For a held-out position, the model is given
   the previous 64 tokens and has to pick the true next token out of ten
   candidates: the true token and nine distractors drawn from the set of tokens
   whose frequency in the training stream is within a factor of two of the true
   token's frequency. Frequency matching matters, because sampling distractors
   uniformly from the vocabulary would mostly draw rare tokens that no model
   confuses with a common one, and the task would be too easy to say anything.
   Reported as top-1 accuracy, mean reciprocal rank, and two baselines measured
   on the same items: uniform guessing (1/10) and picking the most frequent
   candidate.

3. Generation statistics on held-out prompts: distinct-1/2/3 (unique n-grams
   divided by total n-grams), the fraction of 4-grams that repeat an earlier
   4-gram in the same continuation, the fraction of continuations that emit the
   document separator, and the mean length before it does. These are defined
   quantities, not impressions, and they catch the failure that perplexity
   hides: a model that is confident and loops.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .bpe import DOCUMENT_SEPARATOR


def bits_per_token(loss_nats: float) -> float:
    return loss_nats / math.log(2.0)


def bits_per_char(loss_nats: float, chars_per_token: float) -> float:
    """Convert a per-token loss to a per-character one.

    `chars_per_token` is the corpus average, which is exact enough for a
    comparison across tokenizers and is stated as an average wherever reported.
    """
    return bits_per_token(loss_nats) / chars_per_token


@torch.no_grad()
def held_out_loss(model, batches) -> dict:
    """Mean held-out cross entropy over fixed, non-overlapping windows."""
    model.eval()
    total, n = 0.0, 0
    for x, y in batches:
        _, loss, _ = model(x, y)
        total += float(loss) * x.numel()
        n += x.numel()
    model.train()
    loss = total / max(1, n)
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": n}


def _candidate_pool(freq: np.ndarray, target: int, n_distractors: int, rng) -> np.ndarray:
    """Frequency-matched distractors, widened if the bucket is too small."""
    lo, hi = 0.5 * freq[target], 2.0 * freq[target]
    pool = np.flatnonzero((freq >= lo) & (freq <= hi))
    pool = pool[pool != target]
    if pool.size < n_distractors - 1:
        pool = np.flatnonzero(freq > 0)
        pool = pool[pool != target]
    return rng.choice(pool, size=n_distractors - 1, replace=False)


@torch.no_grad()
def cloze_accuracy(
    model,
    valid_ids: np.ndarray,
    train_ids: np.ndarray,
    vocab_size: int,
    n_items: int = 400,
    n_distractors: int = 10,
    context: int = 64,
    batch_size: int = 32,
    seed: int = 0,
    exclude_ids: tuple[int, ...] = (),
    device: str = "cpu",
) -> dict:
    """Ten-way next-token selection on held-out text, with frequency-matched distractors."""
    model.eval()
    rng = np.random.default_rng(seed)
    freq = np.bincount(train_ids.astype(np.int64), minlength=vocab_size).astype(np.float64)

    contexts, targets, candidate_sets = [], [], []
    attempts = 0
    while len(targets) < n_items and attempts < n_items * 50:
        attempts += 1
        pos = int(rng.integers(context, len(valid_ids) - 1))
        target = int(valid_ids[pos])
        if target in exclude_ids or freq[target] < 5:
            continue
        pool = _candidate_pool(freq, target, n_distractors, rng)
        candidates = np.concatenate(([target], pool))
        contexts.append(valid_ids[pos - context : pos].astype(np.int64))
        targets.append(target)
        candidate_sets.append(candidates)

    correct, reciprocal_ranks, unigram_correct = 0, 0.0, 0
    ranks = []
    for start in range(0, len(targets), batch_size):
        x = torch.from_numpy(np.stack(contexts[start : start + batch_size])).to(device)
        logits, _, _ = model(x)
        log_probs = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
        for j in range(x.size(0)):
            idx = start + j
            cand = torch.from_numpy(candidate_sets[idx]).to(device)
            scores = log_probs[j].gather(0, cand)
            order = torch.argsort(scores, descending=True).tolist()
            rank = order.index(0) + 1
            ranks.append(rank)
            correct += int(rank == 1)
            reciprocal_ranks += 1.0 / rank
            freq_cand = freq[candidate_sets[idx]]
            unigram_correct += int(int(np.argmax(freq_cand)) == 0)

    n = max(1, len(ranks))
    model.train()
    return {
        "items": len(ranks),
        "top1_accuracy": correct / n,
        "mrr": reciprocal_ranks / n,
        "chance_accuracy": 1.0 / n_distractors,
        "unigram_baseline_accuracy": unigram_correct / n,
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
        "n_distractors": n_distractors,
        "context_tokens": context,
        "frequency_match_factor": 2.0,
    }


def _ngram_repetition(ids: list[int], n: int = 4) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return 0.0
    seen, repeats = set(), 0
    for g in grams:
        if g in seen:
            repeats += 1
        else:
            seen.add(g)
    return repeats / len(grams)


def _distinct_n(ids: list[int], n: int) -> float:
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


@torch.no_grad()
def generation_stats(
    model,
    tokenizer,
    valid_ids: np.ndarray,
    n_prompts: int = 8,
    prompt_tokens: int = 16,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Sample continuations from held-out prompts and measure them."""
    model.eval()
    rng = np.random.default_rng(seed)
    eot = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    starts = rng.integers(0, max(1, len(valid_ids) - prompt_tokens - 1), size=n_prompts)
    prompts = np.stack([valid_ids[s : s + prompt_tokens].astype(np.int64) for s in starts])
    x = torch.from_numpy(prompts).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        use_cache=True,
        stop_token=eot,
        generator=generator,
    )
    new = out[:, prompt_tokens:].cpu().tolist()

    distinct1 = float(np.mean([_distinct_n(ids, 1) for ids in new]))
    distinct2 = float(np.mean([_distinct_n(ids, 2) for ids in new]))
    distinct3 = float(np.mean([_distinct_n(ids, 3) for ids in new]))
    repeat4 = float(np.mean([_ngram_repetition(ids, 4) for ids in new]))
    lengths = []
    for ids in new:
        lengths.append(ids.index(eot) if eot in ids else len(ids))
    samples = []
    for i in range(min(n_prompts, 4)):
        prompt_text = tokenizer.decode(prompts[i].tolist())
        cont = tokenizer.decode(new[i])
        samples.append({"prompt": prompt_text, "continuation": cont})

    model.train()
    return {
        "prompts": int(n_prompts),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_k": top_k,
        "distinct_1": distinct1,
        "distinct_2": distinct2,
        "distinct_3": distinct3,
        "repeat_4gram_rate": repeat4,
        "endoftext_rate": float(np.mean([eot in ids for ids in new])),
        "mean_tokens_to_endoftext": float(np.mean(lengths)),
        "samples": samples,
    }
