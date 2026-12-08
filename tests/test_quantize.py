"""Dynamic int8 quantization: the model still runs and stays a language model."""

import math

import pytest

torch = pytest.importorskip("torch")

from tinylm.quantize import quantize_dynamic_int8
from tinylm.torch_model import GPT, GPTConfig


def test_quantized_model_runs_and_keeps_its_loss():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=128, block_size=32, n_layer=2, n_head=2, d_model=32)).eval()
    x = torch.randint(0, 128, (2, 32))
    y = torch.randint(0, 128, (2, 32))
    with torch.no_grad():
        _, reference, _ = model(x, y)
    quantized = quantize_dynamic_int8(model)
    with torch.no_grad():
        _, actual, _ = quantized(x, y)
    assert math.isfinite(float(actual))
    # Random weights produce a loss near ln(128); the point is that int8 does not
    # destroy the forward pass, not that it matches bit for bit.
    assert abs(float(reference) - float(actual)) < 0.5


def test_quantized_model_generates():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, block_size=24, n_layer=2, n_head=2, d_model=32)).eval()
    quantized = quantize_dynamic_int8(model)
    out = quantized.generate(torch.tensor([[1, 2, 3]]), 5, temperature=0.0)
    assert out.shape == (1, 8)
