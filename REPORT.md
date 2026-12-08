# tinylm: a small language model stack, trained, evaluated, ablated and served

This report is generated from the results folder of one run by
`scripts/write_report.py`. Every number in it comes from the JSON in that folder.
It describes a run on one CPU core (1 vCPU), 1 GB of RAM, no GPU, and says so wherever the hardware changes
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
used `off`.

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
| Training stories | the first 40,000 stories of `TinyStories-train.txt` |
| Training tokens | 9,633,446 |
| Training characters | 35,758,008 |
| Validation stories | the first 2,000 stories of `TinyStories-valid.txt` |
| Validation tokens | 421,120 |
| Tokenizer | byte-level BPE, 2,048 tokens, trained on the training stories only |
| Characters per token | 3.71 |

The tokenizer is fit on the training stories only, so no validation text reaches
the vocabulary, and the counts above are written to `corpus_meta.json` and copied
into every run's metadata.

### 2.4 Evaluation

Three measurements, because they answer different questions.

**Held-out cross entropy** on fixed, non-overlapping windows of the validation
stream: 32 batches of 8 sequences of 256 tokens, the same windows for every
run and checkpoint. Reported in nats per token, as perplexity, and as bits per
character.

**A frequency-matched cloze task**, the downstream check that is not perplexity.
For each item the model sees the previous 64 held-out tokens and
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
| Hardware | one CPU core (1 vCPU), 1 GB of RAM, no GPU |
| Device used for training | cpu |
| Precision | autocast off |
| PyTorch | 2.14.1+cpu |
| Platform | Linux-7.3.4-x86_64-with-glibc2.35 |
| Run profile | cpu |
| Model | 4 layers, width 128, 4 heads, context 256 |
| Vocabulary | 2,048 |

Every run writes its own `run_meta.json` with the hardware, parameter count,
tokens seen and wall clock, and the figures in `results/` are plotted from those
files.

## 4. Results

### 4.1 The main run

1,088,256 parameters (793,344 without embeddings), trained for
8,003,584 tokens in 1,954 optimizer steps.

| | |
|---|---|
| Parameters | 1,088,256 |
| Tokens trained on | 8,003,584 |
| Optimizer steps | 1,954 |
| Wall clock | 22.7 minutes |
| Throughput | 5,877 tokens per second |
| Final training loss | 3.0546 nats per token |
| Best held-out loss during training | 3.0666 nats per token |
| Final held-out loss | 3.0666 nats per token |
| Held-out perplexity | 21.47 |
| Held-out bits per character | 1.1919 |

That is 7.4 tokens per parameter. Compute-optimal scaling
suggests roughly 20 (Hoffmann et al., 2022), so this run is well below it and the
absolute numbers should be read as "this is what the pipeline produces at this
budget", not as what the architecture can do.

![Loss curves](results/cpu_run/figures/loss_curves.png)

### 4.2 Beyond perplexity

| Measurement | Value |
|---|---|
| Ten-way cloze, top-1 accuracy | 0.828 |
| Ten-way cloze, mean reciprocal rank | 0.897 |
| Uniform-guessing baseline | 0.10 |
| Unigram-frequency baseline | 0.250 |
| Items | 400 |

The unigram baseline is the interesting one: it is what you get from knowing only
how common a word is, and the gap between it and the model is the part that
requires context.

Generation statistics on held-out prompts:

| Measurement | Value |
|---|---|
| Distinct-1 | 0.666 |
| Distinct-2 | 0.942 |
| Distinct-3 | 0.996 |
| Repeated 4-gram rate | 0.002 |
| Continuations that end with the separator | 0.500 |
| Mean tokens before the separator | 101.4 |

Samples from the final model at temperature 1.0, prompt first, continuation after
the arrow:

```text
and chickens. The farmer worked hard every day to take care of them
--> !" The end. They laughed and eating their toys looked at their trob. "Don't worry, you want to make some mountain," he said, the boy inceed. She laughed and said, "This is a or smiles. Water is in the stories soon!" She said yes and said "It's even food!" The And the best friend felt three yearking and grateful to watch the time, and the sumory what this happened. The little lady was gone alone anymore. The lion's face to escle, when the broken paward couldet, the lake the ter of things
```

```text
. His mommy said he was going to go on a boat! He hopped into
--> long shouted near the park with his build. He was very tope, but he lost his mommy.Once there was a walk hope named Timmy. lived in a young the grass. Timmy had best. Timmy loved to play with his family. One day, Timmy was very naughty and didn't. He took womry po hurt his clean up in the end. Finally, he had a housy. Timmy was funny. He tried to hopehep and hisSam. He impresso it up an safe and confused, but Lucy felt being curious and kind. Her mom saw his baby's
```

```text
he started to cry. The librarian was very kind and hugged
--> him. The end of it plant ran after they remembered the driving and soon, and stayed in the sky. They stuck in a seroth and every day after grow. crayons he should never care of theices, been so much fun to climb into the hole!" the little hearts became never could feel the hole with his head.Once there a little girl spider who liked to bent. She loved in the tree and smell in the basket in her fur! One day, her bitterie the car and her friends. It was a change it all finished her fine feeling of taking
```

```text
very happy. "Let's go find more adventures," said Lucy. Sam agreed
--> and his work. He caven though he couldn't answer. They had left the lots of leaing and grewope quest. They felt a hage, and fun and the cross. They ran out to their friends, and the fun. They wanted to seed to bring their toom and play together together. They all the hills and sailing is thech, but a few night was getting still sad.Tomrocogear had loved to play with many blocks. But they saw them, bitger kite, and thirsty fish alone. They wanted to learn. They didn't care
```

### 4.3 Ablations

Every run in this section trained 500,000 tokens with the same batch shape
and the same evaluation windows, so only the thing under test changes.

**Depth versus width, at roughly equal parameter count.**

| Variant | Parameters | Val loss (nats/token) | Bits per character | Cloze top-1 | Seeds | Seed spread (loss) |
|---|---|---|---|---|---|---|
| 2 layers, width 136 | 761,056 | 4.3872 | 1.7052 | 0.690 | 2 | 0.0086 |
| 4 layers, width 96 | 668,736 | 4.5681 | 1.7755 | 0.663 | 2 | 0.0168 |
| 6 layers, width 80 | 651,520 | 4.7092 | 1.8303 | 0.635 | 2 | 0.0023 |

l2_d136 (2 layers, width 136) finished first at 4.3872 nats per token, and the spread across variants (0.3220 nats) is larger than the seed spread within any variant (0.0168), so the ordering is not noise at this budget. What the axis measures is depth against width at a fixed optimization budget: a deeper model in a run this short has fewer updates per layer to fit anything, so part of the gap is optimization difficulty rather than capacity.

**Learning-rate schedule.**

| Variant | Parameters | Val loss (nats/token) | Bits per character | Cloze top-1 | Seeds | Seed spread (loss) |
|---|---|---|---|---|---|---|
| cosine | 668,736 | 4.5765 | 1.7787 | 0.660 | 1 | n/a |
| linear | 668,736 | 4.5790 | 1.7797 | 0.670 | 1 | n/a |
| constant | 668,736 | 4.4858 | 1.7435 | 0.665 | 1 | n/a |

The constant rate won: 1.7435 bits per character against 1.7797 for linear. That is a statement about the budget, not about schedules in general. A cosine decay to a tenth of the peak spends the last third of a short run at a learning rate too small to make progress, and at a few hundred steps the run never reaches the point where that settling is worth it. With a longer budget the ordering is expected to reverse, and the script that generates this table will say so if it does.

**Tokenizer vocabulary.**

| Variant | Parameters | Val loss (nats/token) | Bits per character | Cloze top-1 | Seeds | Seed spread (loss) |
|---|---|---|---|---|---|---|
| v1024 | 570,432 | 4.3604 | 2.0048 | 0.655 | 1 | n/a |
| v2048 | 668,736 | 4.5765 | 1.7787 | 0.660 | 1 | n/a |
| v4096 | 865,344 | 4.5750 | 1.6255 | 0.675 | 1 | n/a |

Per-token loss picks v1024 and bits per character picks v4096. The two units disagree, because a larger vocabulary packs more characters into each token, so a lower per-token loss is not evidence of a better model of the text. Bits per character is the unit to trust when tokenizers differ.

![Ablations](results/cpu_run/figures/ablations.png)

### 4.4 Serving

All measurements on the same machine as the run. The checkpoint is the main run.

**Key/value cache.** Batch 1, 64 prompt tokens, 64 new tokens.

| Path | Seconds | Tokens/s |
|---|---|---|
| With KV cache | 0.026 | 2421.0 |
| No cache, context recomputed per token | 0.185 | 346.5 |

Decoding with the cache is 6.99 times faster at this context length.

**Dynamic batching.** Groups of concurrent requests through the engine, 32 new tokens each.

| Concurrency | Mean batch | p50 (ms) | p95 (ms) | Requests/s | Tokens/s |
|---|---|---|---|---|---|
| 1 | 1.0 | 14.3 | 14.3 | 61.39 | 1964.5 |
| 2 | 2.0 | 20.2 | 20.6 | 89.39 | 2860.6 |
| 4 | 4.0 | 28.9 | 30.3 | 123.73 | 3959.4 |
| 8 | 8.0 | 45.6 | 49.2 | 153.95 | 4926.5 |

**int8 dynamic quantization.**

| Model | p50 latency (ms) | Tokens/s | Val loss | Perplexity | File size (MB) |
|---|---|---|---|---|---|
| float32 | 15.0 | 2138.3 | 3.077 | 21.693 | 4.4 |
| int8 dynamic | 19.4 | 1652.5 | 3.0779 | 21.714 | 2.0 |

int8 changed latency by a factor of 0.77 and held-out loss by +0.0009 nats per token.

**HTTP, end to end.** Real client, real server, 32 new tokens per request. The client shares the
machine with the server, so these numbers include client overhead and are a lower bound.

| Concurrency | p50 (ms) | p95 (ms) | Requests/s | Tokens/s |
|---|---|---|---|---|
| 1 | 26.8 | 28.5 | 36.75 | 1176.1 |
| 4 | 44.2 | 46.0 | 90.18 | 2885.9 |
| 8 | 56.7 | 58.1 | 139.61 | 4467.6 |
| 16 | 107.4 | 113.3 | 139.5 | 4464.0 |

![Serving](results/cpu_run/figures/serving.png)

## 5. What did not work

**bfloat16 on CPU.** bfloat16 autocast measured 2,744 tokens per second against 6,776 in float32, a factor of 0.40. It is slower here, which is why this run used float32. The flag stays because it is the right setting on a GPU with tensor cores.

**A first attempt at the corpus that was quietly wrong.** The first version of
the reader treated every line of the TinyStories files as one story. Stories in
that corpus span several lines, so the training set came out at 1.8M tokens with
165 characters per story instead of 9,633,446 tokens with about 900.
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

**int8 did not deliver a latency win.** int8 was slower here: p50 latency went from 15.0 to 19.4 ms (0.77 times). The matrices in a 1.1M parameter model are small enough that the quantize and dequantize work per call costs more than the int8 matmul saves, and this machine has no int8 vector path that closes the gap. What it did buy was size: the file went from 4.4 MB to 2.0 MB, and held-out loss moved +0.0009 nats per token, which is the useful part. The speed claim does not survive measurement at this size, and the report says so instead of quoting the usual 4x.

**Optimizer steps are the scarce resource at this budget.** The ablation rows in
Section 4.3 are trained for only a few hundred steps, so a deeper model has less time
per layer to fit anything, and the depth-versus-width axis partly measures
optimization difficulty rather than capacity. That is a property of the budget,
not of the architectures.

## 6. Limitations

**The compute budget is the headline limitation.** This run used one CPU core (1 vCPU), 1 GB of RAM, no GPU.
The model is 1,088,256 parameters trained on 8,003,584 tokens, which is
7.4 tokens per parameter against the roughly 20 that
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
