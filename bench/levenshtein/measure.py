"""Measure Sang Levenshtein process elapsed time and per-iteration cost.

Build and run from the repository root:
    target/release/sangc v2 build bench/levenshtein/myers.sg -o /tmp/myers
    python3 bench/levenshtein/measure.py /tmp/myers levenshtein-words.txt

Corpus: https://raw.githubusercontent.com/bddicken/languages/main/levenshtein/levenshtein-words.txt
"""

import hashlib
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

CORPUS_SHA256 = "d56994d755a1c7f7e89a6a35994c58b448ea664e822fb8c81b30d7a7a34967cb"


def elapsed_ms(binary, words, n):
    command = [binary, words, str(n)]
    start = perf_counter_ns()
    output = subprocess.check_output(command)
    elapsed = perf_counter_ns() - start
    expected = b"0\n" if n == 0 else b"554324\n"
    if output != expected:
        sys.exit(f"n={n}: expected stdout {expected!r}, got {output!r}")
    return elapsed / 1_000_000


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python3 measure.py BINARY WORDS")
    binary, words = sys.argv[1:]
    digest = hashlib.sha256(Path(words).read_bytes()).hexdigest()
    if digest != CORPUS_SHA256:
        sys.exit(f"{words}: expected SHA256 {CORPUS_SHA256}, got {digest}")

    single = []
    per_iteration = []
    print("sample  n=0 (ms)  n=1 (ms)  n=10 (ms)")
    for sample in range(1, 6):
        t0, t1, t10 = (elapsed_ms(binary, words, n) for n in (0, 1, 10))
        single.append(t1)
        per_iteration.append((t10 - t0) / 10)
        print(f"{sample:6}  {t0:8.3f}  {t1:8.3f}  {t10:9.3f}")
    print(f"median n=1: {median(single):.3f} ms")
    print(f"median (t10-t0)/10: {median(per_iteration):.3f} ms")


if __name__ == "__main__":
    main()
