#!/usr/bin/env python3
"""Check and time equivalent native reductions with the same number of workers."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from parity.run import measure, FLAGS, LIMIT


def oracle(size, workload):
    if workload == "scramble":
        total = 0
        for x in range(size):
            for _ in range(8):
                x = ((x * 1664525 + 1013904223) ^ (x >> 7)) & 0x7fffffff
            total += x
        return total
    # Compose the modular affine transformation once with unbounded integers.
    # This checks the result independently of any loop or partition scheme.
    modulus = 2147483647
    a, b = 1, 0
    for step in range(8):
        a *= 48271
        b = b * 48271 + step
    a %= modulus
    b %= modulus
    return sum((a * x + b) % modulus for x in range(size))


def benchmark(args, directory):
    source = HERE / f"{args.workload}.sg"
    cpp = (args.cxx, *FLAGS, "-pthread", HERE / "mix.cpp")
    rust = (args.rustc, "--edition=2021", "-O", "-C", "target-cpu=native", HERE / "mix.rs")
    builds = {
        "sang": (args.sangc.resolve(), "v2", "build", source),
        "sang_native": (args.sangc.resolve(), "v2", "build", "--native", source),
        "cpp": cpp,
        "rust": rust,
    }
    if args.workload == "mix":
        builds["cpp_composed"] = (*cpp, "-DCOMPOSED")
        builds["rust_composed"] = (*rust, "--cfg", "composed")
    else:
        builds["cpp"] = (*cpp, "-DSCRAMBLE")
        builds["rust"] = (*rust, "--cfg", "scramble")
    if args.baseline:
        builds["baseline"] = (args.baseline.resolve(), "v2", "build", source)
    paths = [HERE / file for file in ("run.py", source.name, "mix.cpp", "mix.rs",
                                     "../parity/input.hpp", "../parity/run.py")]
    paths.append(args.sangc)
    if args.baseline:
        paths.append(args.baseline)
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(), options=vars(args),
        cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                  if s.startswith("model name")), platform.machine()),
        platform=platform.platform(), affinity=sorted(os.sched_getaffinity(0)),
        initial_load=os.getloadavg(),
        sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        expected={n: oracle(n, args.workload) for n in sorted({0, 1, 2, 7, 16, 127, 65537, args.size})},
        builds={}, trials={})
    binaries = {}
    for name, prefix in builds.items():
        binary = directory / name
        command = [*prefix, "-o", binary]
        result = measure(command)
        binaries[name] = binary
        version = subprocess.check_output([prefix[0], "--version"], text=True).splitlines()[0]
        report["builds"][name] = dict(command=command, version=version, stats=result,
                                       binary_bytes=binary.stat().st_size)
    for workers in args.workers:
        entries = {lang: dict(checks=[], warmups=[], times=[]) for lang in binaries}
        report["trials"][workers] = entries
        for n, answer in report["expected"].items():
            for lang, binary in binaries.items():
                sample = measure([binary, n, workers], answer)
                entries[lang]["checks"].append(dict(size=n, **sample))
        for phase, count in [("warmups", args.warmup), ("times", args.trials)]:
            order = list(binaries)
            for trial in range(count):
                for pos, lang in enumerate(order):
                    sample = measure([binaries[lang], args.size, workers], report["expected"][args.size])
                    entries[lang][phase].append(dict(position=pos, **sample))
                order.reverse()
                if trial % 2:
                    order = order[1:] + order[:1]
        for lang, data in entries.items():
            times = sorted(row["ns"] for row in data["times"])
            data["median_ns"] = statistics.median(times)
            data["p95_ns"] = times[math.ceil(len(times) * 0.95) - 1]
            data["median_cpu_ns"] = statistics.median(row["cpu_ns"] for row in data["times"])
            data["peak_rss_kib"] = max(row["peak_rss_kib"] for row in data["times"])
            data["speedup"] = report["trials"][1][lang]["median_ns"] / data["median_ns"]
            print(f"{workers:2d} {lang:13s} median {data['median_ns']/1e6:8.3f} ms  "
                  f"p95 {data['p95_ns']/1e6:8.3f} ms  CPU {data['median_cpu_ns']/1e6:8.3f} ms  "
                  f"speedup {data['speedup']:.2f}x", flush=True)
    report["final_load"] = os.getloadavg()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("mix", "scramble"), default="mix")
    parser.add_argument("--size", type=int, default=2_000_000)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--sangc", type=Path, default=ROOT / "target/release/sangc")
    parser.add_argument("--baseline", type=Path, help="older sangc supporting par_sum")
    parser.add_argument("--cxx", default=os.getenv("CXX", "g++"))
    parser.add_argument("--rustc", default=os.getenv("RUSTC", "rustc"))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.json is None:
        args.json = ROOT / "target/parallel" / f"{args.workload}.json"
    if not sys.platform.startswith("linux"):
        parser.error("Linux required for wait4 measurements")
    if not 0 <= args.size <= LIMIT or args.trials < 1 or args.warmup < 1:
        parser.error(f"size must be 0..{LIMIT}, trials and warmup must be positive")
    if any(not 1 <= n <= 64 for n in args.workers):
        parser.error("workers must be 1..64")
    args.workers = sorted({1, *args.workers})
    for compiler in (args.sangc, args.baseline):
        if compiler and not (compiler.is_file() and os.access(compiler, os.X_OK)):
            parser.error(f"missing compiler {compiler}")
    with tempfile.TemporaryDirectory() as temp:
        report = benchmark(args, Path(temp))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"JSON: {args.json}")


if __name__ == "__main__":
    main()
