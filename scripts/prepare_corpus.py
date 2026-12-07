"""Strip the Project Gutenberg header and footer from the raw download.

Run this once to regenerate data/alice.txt from the raw file:

    python scripts/prepare_corpus.py /tmp/alice-raw.txt data/alice.txt

The source is Project Gutenberg ebook 11, "Alice's Adventures in Wonderland" by
Lewis Carroll, which is in the public domain in the United States.
"""

import sys
from pathlib import Path

START = "*** START OF THE PROJECT GUTENBERG EBOOK"
END = "*** END OF THE PROJECT GUTENBERG EBOOK"


def main(src: str, dst: str) -> None:
    text = Path(src).read_text(encoding="utf-8")
    start = text.find(START)
    if start != -1:
        text = text[text.find("\n", start) + 1 :]
    end = text.find(END)
    if end != -1:
        text = text[:end]
    text = text.replace("\r\n", "\n").strip() + "\n"
    Path(dst).write_text(text, encoding="utf-8")
    print(f"{dst}: {len(text)} characters")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "data/alice.txt")
