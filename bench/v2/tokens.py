#!/usr/bin/env python3
"""Count characters and model tokens for each benchmark source file.

Both tokenizers are OpenAI's, so the counts say how much text a program costs to
show a model, not how well a model writes it. Run with tiktoken available:

    uv run --offline --with tiktoken python bench/v2/tokens.py
"""
from pathlib import Path

import tiktoken

HERE = Path(__file__).resolve().parent
CASES = ("call_loop", "dot_product", "effects")
LANGUAGES = (("Sang v2", "sg"), ("C++", "cpp"), ("Rust", "rs"))
ENCODINGS = ("o200k_base", "cl100k_base")


def main():
    encodings = {name: tiktoken.get_encoding(name) for name in ENCODINGS}
    for case in CASES:
        print(f"\n{case}")
        print(f"{'language':10} {'characters':>10} " + " ".join(f"{name:>12}" for name in ENCODINGS))
        for label, extension in LANGUAGES:
            source = (HERE / f"{case}.{extension}").read_text()
            counts = " ".join(f"{len(encodings[name].encode(source)):12}" for name in ENCODINGS)
            print(f"{label:10} {len(source):10} {counts}")


if __name__ == "__main__":
    main()
