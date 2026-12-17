"""Time built examples/v2/lines binaries on file-backed standard input.

Run python3 bench/lines.py OLD_BINARY NEW_BINARY. Times include process startup,
input and output. Each workload ends with a matching line without a newline.
"""

import argparse
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


CASES = [
    ("short", 64, 500_000, "z"),
    ("medium", 16_384, 2_048, "z"),
    ("large", 8_388_608, 4, "z"),
    ("repeat", 131_072, 2, "a" * 2_047 + "b"),
]


def measure(binaries, rounds):
    for name, size, count, pattern in CASES:
        with tempfile.TemporaryFile() as data:
            block = b"a" * (size - 1) + b"\n"
            for _ in range(count):
                data.write(block)
            expected = b"match " + pattern.encode()
            data.write(expected)
            samples = [[] for _ in binaries]
            for index in range(rounds + 1):
                order = range(len(binaries))
                for i in reversed(order) if index % 2 else order:
                    data.seek(0)
                    start = time.perf_counter()
                    output = subprocess.check_output([binaries[i], pattern], stdin=data)
                    elapsed = time.perf_counter() - start
                    if output != expected:
                        raise ValueError(f"{binaries[i]} returned incorrect output for {name}")
                    if index:
                        samples[i].append(elapsed * 1000)
            for binary, times in zip(binaries, samples):
                print(f"{name}\t{binary}\t{statistics.median(times):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binaries", type=Path, nargs="+")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    measure([path.resolve() for path in args.binaries], args.rounds)
