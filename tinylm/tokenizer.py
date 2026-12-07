"""A character-level tokenizer.

Characters rather than subwords because the whole point of the exercise is to
see the model learn structure from scratch. A character vocabulary keeps the
output vocabulary small (65 symbols for English prose), which keeps the final
projection cheap and makes samples readable as text from the very first step.
"""

from __future__ import annotations

import json


class CharTokenizer:
    """Maps characters to integer ids and back.

    The vocabulary is built from the training text. Any character that was not
    in that text maps to a dedicated unknown id instead of raising, so the model
    can still run on text it has never seen.
    """

    def __init__(self, chars: list[str] | None = None) -> None:
        self.chars: list[str] = list(chars) if chars else []
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(self.chars)}
        self.unk_id: int = self.stoi.get("\x00", -1)

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        # Reserve \x00 as the unknown symbol. It never appears in the corpus.
        chars = ["\x00"] + sorted(set(text))
        return cls(chars)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unk = self.unk_id if self.unk_id >= 0 else 0
        return [self.stoi.get(c, unk) for c in text]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.unk_id:
                out.append("?")
            elif 0 <= i < len(self.chars):
                out.append(self.chars[i])
        return "".join(out)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.chars}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"])

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"
