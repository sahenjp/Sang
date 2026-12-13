#!/usr/bin/env python3
"""Compare complete program sizes and median native process times."""
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRIALS = 5
CASES = {"fib": "267914296", "dot_product": "879999047"}


def pieces(source):
    # Approximate word pieces, independent of a particular model's vocabulary.
    return len(re.findall(r"[a-zA-Z]{1,4}|[0-9]{1,3}|[^\s]|\n", source))


def benchmark(case, expected, directory):
    binaries = []
    commands = {
        "sg": [ROOT / "target/release/sangc", "build"],
        "cpp": ["g++", "-O3", "-march=native"],
        "rs": ["rustc", "-O", "-C", "target-cpu=native"],
        "py": None,
    }
    print(f"\n{case}   characters  approx_pieces")
    for kind, command in commands.items():
        folder = ROOT / "examples" if kind == "sg" else HERE
        path = folder / f"{case}.{kind}"
        source = path.read_text()
        print(f"{kind:4} {len(source):12} {pieces(source):14}")
        if command:
            binary = directory / kind
            subprocess.run([*command, path, "-o", binary], check=True)
            binaries.append(binary)

    times = {binary: [] for binary in binaries}
    for trial in range(TRIALS + 1):
        for binary in binaries:
            start = time.perf_counter()
            output = subprocess.check_output([binary], text=True).strip()
            elapsed = time.perf_counter() - start
            if output != expected:
                raise ValueError(f"{binary.name}: expected {expected}, got {output}")
            if trial:
                times[binary].append(elapsed)
        binaries.append(binaries.pop(0))
    print(f"verified {expected}, median of {TRIALS} runs")
    for binary, samples in times.items():
        print(f"{binary.name:4} {statistics.median(samples) * 1000:.2f} ms")


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, answer in CASES.items():
            benchmark(name, answer, Path(tmp))
