"""Post-training int8 quantization of the linear layers.

Dynamic quantization stores every linear weight as int8 and quantizes
activations on the fly at run time. It needs no calibration data, which is why
it is the right first step for a CPU deployment: the model shrinks about 4x on
disk, the matmuls run in int8, and the only accuracy risk is the weight
rounding.

Two honest notes. The tied output projection is a matmul against the embedding
matrix rather than an nn.Linear, so it stays in float32; the rest of the model
does not. And dynamic quantization does not touch attention itself, only the
four projections and the two feed-forward layers in each block, so the speedup
is bounded by the fraction of time spent in those matmuls.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import torch
import torch.nn as nn


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """Return an int8 dynamic-quantized copy of the model."""
    model = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def save(model: nn.Module, path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return os.path.getsize(path)


def load(path: str | Path) -> nn.Module:
    return torch.load(path, map_location="cpu", weights_only=False)
