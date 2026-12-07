import numpy as np

from tinylm.config import Config
from tinylm.model import Model
from tinylm.sample import generate
from tinylm.tokenizer import CharTokenizer


def make_model():
    cfg = Config(vocab_size=20, block_size=8, n_layer=1, n_head=2, d_model=16, dtype="float64")
    return Model(cfg, seed=0)


def test_generation_length_and_determinism():
    tok = CharTokenizer(["\x00"] + [chr(97 + i) for i in range(19)])
    model = make_model()
    a = generate(model, tok, prompt="abc", n_tokens=40, seed=1)
    b = generate(model, tok, prompt="abc", n_tokens=40, seed=1)
    assert len(a) == 40
    assert a == b


def test_generation_respects_block_size():
    tok = CharTokenizer(["\x00"] + [chr(97 + i) for i in range(19)])
    model = make_model()
    text = generate(model, tok, prompt="abcdefgh", n_tokens=30, seed=2)
    assert len(text) == 30


def test_top_k_limits_the_choices():
    tok = CharTokenizer(["\x00"] + [chr(97 + i) for i in range(19)])
    model = make_model()
    text = generate(model, tok, prompt="a", n_tokens=20, top_k=1, seed=3)
    # With top_k=1 the sampler always takes the argmax, so the output is fixed
    # by the model and every seed produces the same text.
    other = generate(model, tok, prompt="a", n_tokens=20, top_k=1, seed=99)
    assert text == other


def test_checkpoint_roundtrip_supports_sampling(tmp_path):
    """Saving a checkpoint and loading it back must give a usable model.

    This covers the path the command line uses, which is easy to break when the
    loader's return value changes.
    """
    from tinylm.train import load_checkpoint, save_checkpoint

    tok = CharTokenizer(["\x00"] + [chr(97 + i) for i in range(19)])
    model = make_model()
    save_checkpoint(model, tok, tmp_path)
    loaded, loaded_tok, optim_state, history, samples = load_checkpoint(tmp_path)

    assert loaded_tok.chars == tok.chars
    assert optim_state is None
    assert history is None
    assert samples == {}
    text = generate(loaded, loaded_tok, prompt="a", n_tokens=10, seed=0)
    assert len(text) == 10
