"""tinylm: a character-level transformer language model in plain NumPy.

The package is deliberately small. There is no framework underneath it: the
attention block, the layer normalization, the loss, the backward pass and the
optimizer are all written out by hand in numpy so that every number that moves
during training can be traced to a line of code.
"""

from .config import Config
from .model import Model, init_params, num_params, param_names
from .tokenizer import CharTokenizer

__all__ = [
    "Config",
    "Model",
    "init_params",
    "num_params",
    "param_names",
    "CharTokenizer",
]

__version__ = "0.1.0"
