# tinylm

A character-level transformer language model written from scratch in NumPy.

No PyTorch, no TensorFlow, no JAX, no pretrained weights, nothing to download at
run time. The tokenizer, the embeddings, multi-head self-attention, layer
normalization, the feed-forward block, the softmax cross-entropy loss, the
backward pass through all of them, and Adam are each a short piece of explicit
matrix arithmetic. The model trains on a laptop CPU in about ten minutes and
writes passable Victorian English.

The part that matters is the part a framework hides: the gradient. Every
analytic gradient in this repository is compared against central finite
differences, on every parameter, in `tests/test_gradients.py`.

![Architecture](docs/architecture.svg)

## Results

One run, one CPU core, 1500 steps.

| | |
|---|---|
| Parameters | 349,152 |
| Layers / heads / width | 3 / 4 / 96 |
| Context | 64 characters |
| Vocabulary | 76 characters |
| Corpus | 151,095 characters (130,140 train, 14,460 validation) |
| Steps, batch size | 1500, 24 |
| Validation loss | 4.3713 to **1.5183** nats per character |
| Validation perplexity | 79.10 to **4.56** |
| Best validation loss seen | 1.5129 at step 1400 |
| Training loss at step 1500 | 1.2220 |
| Wall clock | about 9.5 minutes |

![Loss curve](results/loss_curve.png)

Perplexity is `exp(loss)`, so 4.56 means the model is on average as uncertain as
if it were choosing between about 4.5 equally likely next characters. Uniform
guessing over 76 characters would be 76.

## Quick start

```bash
pip install -r requirements.txt

# train (about ten minutes on one CPU core)
python -m tinylm train --steps 1500 --out runs/base

# write 300 characters from the trained checkpoint
python -m tinylm sample --checkpoint runs/base --tokens 300 --prompt "Alice was "

# compare every analytic gradient against finite differences
python -m tinylm gradcheck --n-layer 2 --n-head 2 --d-model 12 --block-size 8 --batch-size 2

# run the tests
python -m pytest tests
```

Training accepts `--max-seconds N`, which stops the run cleanly between steps and
writes a full resume point, and `--resume DIR`, which continues from it. The
learning rate schedule is computed from the global step, so a run split across
several processes is the same 1500-step run as one that never stopped. The run
reported above was trained in seven such pieces.

## How it works

### Data and tokenizer

The corpus is a single text file. `CharTokenizer.fit` builds a sorted vocabulary
of its characters plus one reserved unknown symbol, so text outside the training
set still encodes instead of raising. Characters rather than subwords keeps the
output vocabulary at 76, which keeps the final projection small and makes
samples readable as text within a few hundred steps, which in turn makes
debugging possible by eye.

### The forward pass

For a batch of token ids `(B, T)`:

```text
x = tok_emb[idx] + pos_emb[:T]                    (B, T, C)
repeat n_layer times:
    h = LayerNorm(x)                              pre-normalization
    q, k, v = h @ Wq, h @ Wk, h @ Wv              (B, T, C) each
    scores = q k^T / sqrt(head_dim)               (B, heads, T, T)
    scores = where(causal_mask, scores, -inf)
    attn = softmax(scores)
    x = x + (attn @ v reshaped) @ Wo              attention sublayer
    m = LayerNorm(x)
    x = x + GELU(m @ W1) @ W2                     feed-forward sublayer
xf = LayerNorm(x)
logits = xf @ tok_emb^T                           weight tying
loss = mean cross entropy(logits, targets)
```

Four decisions in that sketch are worth defending.

**Pre-normalization.** Each sublayer normalizes its input and adds its output
back onto the residual stream, rather than normalizing after the add. This keeps
the residual stream itself unnormalized, so the gradient can travel from the
loss to the first layer through a path of pure additions. Post-normalization
stacks need learning rate warmup to train at all; this arrangement is stable
without it, which is why GPT-2 and everything after it use it.

**Scaling by `1/sqrt(head_dim)`.** A dot product of two independent vectors with
unit variance entries has variance equal to the dimension. Without the scale,
the logits entering the softmax grow with head width, the softmax saturates, and
the gradient through it vanishes. Dividing by the square root restores unit
variance.

**The causal mask.** Position `t` may attend to positions `0..t` and nothing
after. Masked entries are set to `-inf` before the softmax, so the weights on
them come out exactly zero rather than merely small. That exactness is what
`tests/test_attention.py` checks, along with the property that changing a later
token cannot change an earlier position's logits.

**Weight tying.** The output projection reuses the token embedding matrix
(`logits = xf @ tok_emb^T`). It removes 76 x 96 parameters, which is small here,
and it forces one vector per character to serve as both its input and its output
representation. The backward pass has to add the two gradient paths into that
one matrix, which is the kind of detail that silently breaks a from-scratch
implementation if it is forgotten.

### The backward pass

Every layer is differentiated by hand. The chain runs from the loss back to the
embeddings, and each step below is a few lines in `tinylm/model.py` or
`tinylm/ops.py`.

**Softmax cross entropy.** With `p = softmax(logits)` and `N` predicted tokens:

```text
dlogits = (p - onehot(target)) / N
```

The softmax Jacobian and the log cancel. This is the single most useful
cancellation in the whole subject, and it is why the loss is never computed any
other way.

**Layer normalization.** Normalization couples every element of a row to every
other element, so the gradient is not `dout * gain`. With `x_hat` the normalized
input and `D` the row width:

```text
dx = (inv_std / D) * (D * d_x_hat - sum(d_x_hat) - x_hat * sum(d_x_hat * x_hat))
```

The two correction terms carry the dependency of the mean and the variance on
the input. Dropping either one still trains, badly, which is exactly the failure
mode a numerical check catches and a loss curve does not.

**Attention.** With `y = attn @ v` and `attn = softmax(scores)`:

```text
dV     = attn^T @ dy
dAttn  = dy @ v^T
dScores = attn * (dAttn - sum(dAttn * attn, axis=-1))    softmax backward
dQ     = dScores @ k * scale
dK     = dScores^T @ q * scale
```

Masked positions have `attn = 0`, so their `dScores` is zero with no extra
masking step.

**GELU, residuals, embeddings.** GELU is differentiated through its tanh
approximation. Residual adds pass the gradient through unchanged and sum the two
branches. Embeddings accumulate with `np.add.at`, because a character that
appears many times in one batch must receive the sum of its rows' gradients, and
plain fancy indexing would keep only the last one.

### Adam and the schedule

Adam keeps a first and second moment per parameter, corrects both for their
initialization at zero, and steps by `lr * m_hat / (sqrt(v_hat) + eps)`. The
learning rate warms up linearly over 100 steps, then decays on a cosine to 10
percent of peak. Warmup exists because the second moment estimate is unreliable
for the first few steps, and the cosine tail lets the model settle instead of
bouncing around the minimum at a constant step size.

### What the gradient check proves

`tinylm/gradcheck.py` perturbs each parameter entry by `+eps` and `-eps`,
measures the change in loss, and compares the central difference against the
analytic gradient:

```text
dL/dtheta ~= (L(theta + eps) - L(theta - eps)) / (2 * eps)
```

On the reference configuration (`--n-layer 2 --n-head 2 --d-model 12
--block-size 8`), the check covers 4,668 parameter entries: every
entry of every tensor. None fail. The worst relative error among
entries carrying real signal is 2.21e-05, and the worst absolute error is
9.6e-10. Both are at the level of finite-difference truncation error,
which is what a correct gradient looks like.

Two honest limits. First, a gradient check compares against the finite
difference of the function the code actually computes, so it cannot catch a bug
in the forward pass that the backward pass faithfully reproduces; a wrong mask in
both would pass. That is why the causal tests exist separately. Second, entries
whose true gradient is near zero cannot be judged by relative error, so they are
judged by absolute error, and the headline number above is restricted to entries
that carry signal.

### Tests

| File | What it covers |
|---|---|
| `tests/test_gradients.py` | every parameter against finite differences, in both attention modes |
| `tests/test_ops.py` | each numeric block on its own: softmax, layer norm, GELU, cross entropy |
| `tests/test_attention.py` | causality: future tokens cannot change past logits, mask weights are exactly zero |
| `tests/test_tokenizer.py` | round trip, unknown characters, save and load |
| `tests/test_training.py` | a step lowers the loss, Adam's first step, the schedule's shape |
| `tests/test_sampling.py` | output length, determinism, top-k |

The suite runs in about five seconds and needs no network and no API key.

## Ablation

Two questions, answered with the same budget, seed and data order, so only the
thing under test changes. Each variant trains 500 steps at `d_model` 64, 3
layers, batch 16, context 48. The smaller budget than the main run is deliberate:
five variants had to fit in a few minutes.

| Variant | Head dim | Validation loss | Perplexity |
|---|---|---|---|
| 1 head (attention) | 64 | 2.0965 | 8.14 |
| 2 heads (attention) | 32 | 2.0717 | 7.94 |
| 4 heads (attention) | 16 | 2.0679 | 7.91 |
| 8 heads (attention) | 8 | 2.0739 | 7.96 |
| 4 heads, attention replaced by causal mean pool | 16 | 2.3175 | 10.15 |

Three readings:

1. **Attention earns its keep.** Replacing the attention weights with a fixed
   causal running mean costs 0.25 nats, the largest gap in the table, and the
   model that cannot choose what to look at is the only one above 10 perplexity.
   The value projection is still there in that variant, so the loss comes from
   losing the learned weighting, not from losing the ability to mix positions.
2. **More heads helps, up to a point.** One head is clearly the worst causal
   variant: a single head must average every relation it tracks into one weight
   distribution. Two to four heads recover most of the gap.
3. **Eight heads is not better here.** At a fixed width, more heads means
   smaller heads, and at 8 dimensions per head the model is worse than at 16.
   With one seed and a 500-step budget, the difference between 2, 4 and 8 heads
   is small enough that it should be read as "no clear winner" rather than as a
   ranking. The 0.25 nat attention gap is far larger than this noise and is the
   result worth quoting.

## Samples

The same model, prompted with a newline, at two points in training. Sampling is
temperature 1.0 from the model's own distribution.

Step 250, validation loss 2.33:

```text
we Ant shis
“Alend had pon’wlit at gnow okinck patldice mof ik one weasinur, “the nond watow
twr woredit oly
```

Step 1500, validation loss 1.52:

```text
“Yes,” she said tem too takes, as a pity!” she said Alice, white all what they drown so began.
The wallowed before be said up
```

The progression is the useful part. At 250 steps the model has character
statistics and word shapes but no grammar. By 1500 it has dialogue punctuation,
speaker turns, and the names from the corpus, and its mistakes are the mistakes
of a small model: an invented word where a real one was likely, a sentence that
starts well and loses its thread.

## Deliberate simplifications

Each of these is a choice, not an oversight:

- **No dropout.** With 349k parameters and a 130k character corpus the model can
  overfit in principle, but the gap between training and validation loss stayed
  small for the whole run, so regularization would have bought nothing.
- **No gradient clipping.** Adam's normalized step already bounds how far a
  parameter moves per step, and the loss never spiked.
- **No mixed precision, no fused kernels.** Both would obscure the arithmetic
  that this repository exists to show.
- **Dense attention with an explicit mask matrix.** Real implementations avoid
  materializing the mask and the full attention matrix. At 64 tokens, clarity is
  worth more than the memory.
- **Learned positional embeddings, not rotary.** Simpler to explain, and at this
  context length the difference does not show.
- **Sampling without a KV cache.** Every generated token re-runs the full
  context. At 64 tokens that is a few milliseconds, and the code stays short.

## What would change to scale it

- **Data first.** A 349k parameter model on 151k characters is data-limited well
  before it is capacity-limited. More text helps more than more parameters.
- **Mixed precision.** Keeping activations in bfloat16 with float32 master
  weights roughly doubles throughput and halves memory.
- **Tiled attention.** Computing attention in blocks that fit in cache, without
  ever materializing the full `T x T` matrix, is what makes long contexts
  practical.
- **Rotary position embeddings and a longer context.** Learned positional tables
  cannot generalize past `block_size`; rotary embeddings can.
- **Gradient accumulation and a real batch size.** The gradient noise at batch 24
  is high, and the schedule is tuned around it.
- **A KV cache for generation**, turning sampling from quadratic in the number of
  tokens to linear.
- **A GPU and a framework.** Past a few million parameters, hand-written NumPy
  backpropagation is a teaching tool rather than a training system. Knowing what
  it does is what makes the framework's behavior legible.

## Repository layout

```text
tinylm/
  config.py       model shape, validated
  tokenizer.py    character vocabulary
  ops.py          softmax, layer norm, GELU, cross entropy, each with a backward
  model.py        parameter init, forward, backward, weight tying
  optim.py        Adam, warmup and cosine schedule
  data.py         corpus loading, train/val split, batch sampling
  train.py        training loop, evaluation, checkpoint and resume
  sample.py       generation
  gradcheck.py    finite-difference gradient checking
  cli.py          python -m tinylm {train,sample,gradcheck}
tests/            pytest suite
scripts/          corpus preparation, ablation sweep, diagram and plot generation
data/alice.txt    the corpus
docs/             architecture diagram
results/          metrics, ablation output, loss curve
.github/workflows/ci.yml
```

## Reproducing the numbers

```bash
# main run (add --max-seconds to split it across processes)
python -m tinylm train --steps 1500 --batch-size 24 --block-size 64 \
  --n-layer 3 --n-head 4 --d-model 96 --lr 3e-3 --warmup 100 \
  --eval-interval 100 --sample-interval 250 --out runs/base

# ablation, one variant at a time
python scripts/ablation.py --only causal_4head meanpool_4head

# figures
python scripts/plot_curves.py runs/base/metrics.json results/loss_curve.png
python scripts/make_diagram.py
```

`runs/base/metrics.json` holds the loss history, `results/ablation.json` holds
the ablation, and `runs/base/samples.json` holds the checkpoint samples. The
numbers in this README come from those files.

## Corpus

`data/alice.txt` is *Alice's Adventures in Wonderland* by Lewis Carroll, from
Project Gutenberg ebook 11. The text is in the public domain in the United
States. `scripts/prepare_corpus.py` strips the Project Gutenberg header and
footer from the raw download and documents how to regenerate the file.

## License

MIT. See `LICENSE`.
