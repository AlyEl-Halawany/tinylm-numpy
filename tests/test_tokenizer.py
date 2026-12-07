import numpy as np

from tinylm.tokenizer import CharTokenizer


def test_roundtrip_is_lossless():
    text = "Hello, Alice!\nDown the rabbit-hole 123.\n"
    tok = CharTokenizer.fit(text)
    assert tok.decode(tok.encode(text)) == text


def test_vocabulary_is_sorted_and_unique():
    tok = CharTokenizer.fit("cabba")
    assert tok.chars[1:] == ["a", "b", "c"]
    assert tok.vocab_size == 4


def test_unknown_character_maps_to_unk_id():
    tok = CharTokenizer.fit("abc")
    ids = tok.encode("aZb")
    assert ids[0] == tok.stoi["a"]
    assert ids[1] == tok.unk_id
    assert ids[2] == tok.stoi["b"]
    assert tok.decode([ids[1]]) == "?"


def test_save_and_load(tmp_path):
    tok = CharTokenizer.fit("hello world")
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    loaded = CharTokenizer.load(str(path))
    assert loaded.chars == tok.chars
    assert loaded.encode("hello") == tok.encode("hello")


def test_encode_returns_ints_in_range():
    tok = CharTokenizer.fit("abc")
    ids = tok.encode("abcabc")
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < tok.vocab_size for i in ids)
