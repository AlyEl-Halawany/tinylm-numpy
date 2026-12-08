"""A dynamic-batching inference engine with a key/value cache.

The problem this solves: one request at a time leaves the CPU idle during the
sampling and HTTP overhead, and recomputing the whole context for every new
token wastes most of the arithmetic. Two fixes, both standard in production
serving and both implemented here rather than called from a library.

1. A key/value cache. The prompt is prefilled once, and each new token costs one
   position of attention instead of a full pass over the context.

2. Dynamic batching. Requests are queued and the engine waits up to
   `max_wait_ms` for more of them to arrive, then decodes the whole group
   together. Grouping matters because a batch of 8 costs little more than a
   batch of 1 on the same core: the matmuls are the same shape for every
   sequence.

What is deliberately not here: continuous batching (a sequence that finishes
frees its slot mid-batch), paged attention, and batched prefill. All three are
the right next step for a real deployment and all three would obscure the part
that is worth reading. The limitation is stated in the report.

How padding works, since it is the fiddly part. Sequences in a batch have
different prompt lengths, so their caches have different lengths. The engine
left-pads every cache to the longest one in the batch, and passes an explicit
mask that hides the padded positions, plus per-sequence position ids. Without
the mask the model would attend to zeros; without the position ids it would
believe every sequence started at position zero.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..torch_model import GPT, GPTConfig


@dataclass
class GenerateRequest:
    prompt_ids: list[int]
    max_new_tokens: int = 32
    temperature: float = 1.0
    top_k: int | None = None


@dataclass
class GenerateResult:
    token_ids: list[int]
    text: str | None
    finish_reason: str
    latency_ms: float


@dataclass
class _Sequence:
    request: GenerateRequest
    future: Future
    cache: list
    next_logits: torch.Tensor
    n_prompt: int
    generated: list[int] = field(default_factory=list)
    started: float = field(default_factory=time.time)


def load_model(checkpoint: str | Path, device: str = "cpu") -> GPT:
    """Load a model saved by the trainer."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = GPTConfig.from_dict(ckpt.get("model_cfg", {}))
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


class DynamicBatcher:
    def __init__(
        self,
        model: GPT,
        tokenizer=None,
        max_batch_size: int = 8,
        max_wait_ms: float = 10.0,
        device: str = "cpu",
        eot_id: int | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.device = device
        self.eot_id = eot_id
        self.block_size = model.cfg.block_size
        self.n_layer = model.cfg.n_layer
        self.n_head = model.cfg.n_head
        self.head_dim = model.cfg.head_dim
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._generator = torch.Generator(device=device).manual_seed(seed)
        self.stats = {"requests": 0, "batches": 0, "batch_sizes": [], "tokens": 0}

    # -------------------------------------------------------------- lifecycle
    def start(self) -> "DynamicBatcher":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="batcher", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5)

    def submit(self, request: GenerateRequest) -> Future:
        future: Future = Future()
        self._queue.put((request, future))
        return future

    def generate(self, request: GenerateRequest, timeout: float | None = None) -> GenerateResult:
        """Synchronous convenience wrapper, used by the benchmarks."""
        return self.submit(request).result(timeout=timeout)

    # ------------------------------------------------------------------- loop
    def _collect(self):
        first = self._queue.get()
        if first is None:
            return []
        items = [first]
        deadline = time.time() + self.max_wait_ms / 1000.0
        while len(items) < self.max_batch_size:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                item = self._queue.get(timeout=remaining)
            except queue.Empty:
                break
            if item is None:
                self._stop.set()
                break
            items.append(item)
        return items

    def _loop(self) -> None:
        while not self._stop.is_set():
            items = self._collect()
            if not items:
                continue
            try:
                self._run_batch(items)
            except Exception as exc:  # surface the failure to every waiter
                for _, future in items:
                    if not future.done():
                        future.set_exception(exc)

    @torch.no_grad()
    def _run_batch(self, items) -> None:
        self.stats["batches"] += 1
        self.stats["batch_sizes"].append(len(items))
        self.stats["requests"] += len(items)

        sequences = []
        for request, future in items:
            ids = torch.tensor([request.prompt_ids], dtype=torch.long, device=self.device)
            if ids.size(1) + request.max_new_tokens > self.block_size:
                future.set_exception(
                    ValueError(
                        f"prompt of {ids.size(1)} tokens plus {request.max_new_tokens} new tokens "
                        f"exceeds block_size {self.block_size}"
                    )
                )
                continue
            logits, _, cache = self.model(ids)
            sequences.append(
                _Sequence(
                    request=request,
                    future=future,
                    cache=cache,
                    next_logits=logits[:, -1, :],
                    n_prompt=ids.size(1),
                )
            )
        if not sequences:
            return

        max_new = max(s.request.max_new_tokens for s in sequences)
        for _ in range(max_new):
            active = [s for s in sequences if not s.future.done()]
            if not active:
                break
            # Sample from the logits the previous step (or the prefill) produced.
            logits = torch.cat([s.next_logits for s in active], dim=0)
            for i, seq in enumerate(active):
                token = GPT._sample(
                    logits[i : i + 1],
                    seq.request.temperature,
                    seq.request.top_k,
                    self._generator,
                )
                token_id = int(token.item())
                seq.generated.append(token_id)
                self.stats["tokens"] += 1
                if self.eot_id is not None and token_id == self.eot_id:
                    self._finish(seq, "endoftext")
                elif len(seq.generated) >= seq.request.max_new_tokens:
                    self._finish(seq, "length")
            # Advance the cache of every sequence that is still generating.
            active = [s for s in sequences if not s.future.done()]
            if not active:
                break
            self._batched_step(active)
        for seq in sequences:
            if not seq.future.done():
                self._finish(seq, "length")

    @torch.no_grad()
    def _batched_step(self, active: list[_Sequence]) -> None:
        """Feed the last sampled token of every active sequence, with padded caches."""
        b = len(active)
        lengths = [s.cache[0][0].size(2) for s in active]
        n_key = max(lengths)
        device = self.device
        padded = []
        for layer in range(self.n_layer):
            k = torch.zeros(b, self.n_head, n_key, self.head_dim, device=device)
            v = torch.zeros(b, self.n_head, n_key, self.head_dim, device=device)
            for i, seq in enumerate(active):
                length = lengths[i]
                k[i : i + 1, :, n_key - length :, :] = seq.cache[layer][0]
                v[i : i + 1, :, n_key - length :, :] = seq.cache[layer][1]
            padded.append((k, v))
        mask = torch.zeros(b, 1, 1, n_key + 1, dtype=torch.bool, device=device)
        for i, length in enumerate(lengths):
            mask[i, 0, 0, n_key - length :] = True
        positions = torch.tensor([[length] for length in lengths], dtype=torch.long, device=device)
        tokens = torch.tensor([[s.generated[-1]] for s in active], dtype=torch.long, device=device)
        logits, _, new_padded = self.model(tokens, caches=padded, positions=positions, mask=mask)
        for i, seq in enumerate(active):
            length = lengths[i]
            seq.cache = [
                (k[i : i + 1, :, n_key - length :, :], v[i : i + 1, :, n_key - length :, :])
                for k, v in new_padded
            ]
            seq.next_logits = logits[i : i + 1, -1, :]

    def _finish(self, seq: _Sequence, reason: str) -> None:
        if seq.future.done():
            return
        text = None
        if self.tokenizer is not None:
            text = self.tokenizer.decode(seq.generated, skip_special_tokens=False)
        seq.future.set_result(
            GenerateResult(
                token_ids=seq.generated,
                text=text,
                finish_reason=reason,
                latency_ms=(time.time() - seq.started) * 1000.0,
            )
        )

    def summary(self) -> dict:
        sizes = self.stats["batch_sizes"]
        return {
            "requests": self.stats["requests"],
            "batches": self.stats["batches"],
            "mean_batch_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
            "max_batch_size_seen": max(sizes) if sizes else 0,
            "generated_tokens": self.stats["tokens"],
            "max_batch_size": self.max_batch_size,
            "max_wait_ms": self.max_wait_ms,
        }
