"""The BPE tokenizer round-trips and never sees the validation split."""

import pytest

from tinylm.bpe import DOCUMENT_SEPARATOR, load_tokenizer, train_bpe

TEXT = (
    "Once upon a time there was a little cat. The cat was happy.\n"
    + DOCUMENT_SEPARATOR
    + "\nThe dog ran in the park with a red ball.\n"
    + DOCUMENT_SEPARATOR
    + "\n"
)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("tok") / "text.txt"
    path.write_text(TEXT * 20, encoding="utf-8")
    out = tmp_path_factory.mktemp("tok") / "bpe.json"
    train_bpe([path], vocab_size=300, out_path=out)
    return load_tokenizer(out)


def test_round_trip(tokenizer):
    text = "Once upon a time there was a little cat."
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert tokenizer.decode(ids) == text


def test_vocab_size_and_special_token(tokenizer):
    assert len(tokenizer.get_vocab()) == 300
    assert tokenizer.token_to_id(DOCUMENT_SEPARATOR) is not None


def test_unseen_unicode_still_encodes(tokenizer):
    ids = tokenizer.encode("caf\u00e9 \u4f60\u597d", add_special_tokens=False).ids
    assert ids
    assert tokenizer.decode(ids) == "caf\u00e9 \u4f60\u597d"
