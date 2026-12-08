"""The evaluation metrics are arithmetic, so they can be checked by hand."""

import math

from tinylm.evaluate import _distinct_n, _ngram_repetition, bits_per_char, bits_per_token


def test_bits_per_token():
    assert math.isclose(bits_per_token(math.log(2)), 1.0)


def test_bits_per_char_divides_by_characters_per_token():
    assert math.isclose(bits_per_char(math.log(2), 4.0), 0.25)


def test_distinct_n():
    assert _distinct_n([1, 1, 1, 1], 1) == 0.25
    assert _distinct_n([1, 2, 3, 4], 2) == 1.0


def test_repetition_rate():
    assert _ngram_repetition([1, 2, 3, 4, 1, 2, 3, 4], 4) == 0.2
    assert _ngram_repetition([1, 2, 3, 4, 5, 6, 7, 8], 4) == 0.0
