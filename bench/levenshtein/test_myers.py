"""Run with python3 bench/levenshtein/test_myers.py /path/to/built-myers."""

from itertools import combinations
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def cases():
    yield b""
    yield b"\nsolo\n\n"
    yield b"kitten\nsitting\n\nkitten\n"
    yield b"a\nb\n" * 130
    rng = random.Random(42)
    for n in (59, 60, 61, 120, 121, 750):
        word = bytes(rng.choices(b"abcd", k=n))
        yield word + b"\n" + word
        yield word + b"\n" + word[1:] + b"xyz"
        yield word + b"\n" + word[::-1]
    yield b"a" * 750 + b"\na\n" + b"b" * 120


def main(binary):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "words.txt"
        for index, data in enumerate(cases(), 1):
            path.write_bytes(data)
            words = [word for word in data.split(b"\n") if word]
            expected = sum(distance(a, b) for a, b in combinations(words, 2))
            for iters in (1, 3):
                actual = int(subprocess.check_output([binary, path, str(iters)]))
                if actual != expected:
                    raise AssertionError(
                        f"case {index}, iters={iters}, expected {expected}, got {actual}"
                    )
    print(f"{index} cases passed with 1 and 3 iterations")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
