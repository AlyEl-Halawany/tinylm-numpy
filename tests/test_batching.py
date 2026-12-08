"""Batched decoding with padded caches must equal one sequence at a time."""

import pytest

torch = pytest.importorskip("torch")

from tinylm.serving.engine import DynamicBatcher, GenerateRequest
from tinylm.torch_model import GPT, GPTConfig


def test_batched_generation_matches_single_sequence():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=256, block_size=64, n_layer=3, n_head=4, d_model=64)).eval()
    engine = DynamicBatcher(model, max_batch_size=4, max_wait_ms=25.0, seed=0).start()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9], [10], [11, 12, 13, 14]]
    futures = [engine.submit(GenerateRequest(prompt_ids=p, max_new_tokens=10, temperature=0.0)) for p in prompts]
    results = [f.result(timeout=60) for f in futures]
    engine.stop()
    for prompt, result in zip(prompts, results):
        reference = model.generate(torch.tensor([prompt]), 10, temperature=0.0, use_cache=True)[0, len(prompt) :].tolist()
        assert result.token_ids == reference


def test_engine_reports_batch_statistics():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, d_model=32)).eval()
    engine = DynamicBatcher(model, max_batch_size=4, max_wait_ms=50.0, seed=0).start()
    futures = [engine.submit(GenerateRequest(prompt_ids=[1, 2, 3], max_new_tokens=4, temperature=0.0)) for _ in range(4)]
    for future in futures:
        future.result(timeout=60)
    summary = engine.summary()
    engine.stop()
    assert summary["requests"] == 4
    assert summary["batches"] >= 1
    assert summary["mean_batch_size"] >= 1.0
