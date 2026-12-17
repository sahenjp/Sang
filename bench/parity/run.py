#!/usr/bin/env python3
"""Measure verified whole-process runs on Linux."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = ("dot", "recurrence", "histogram", "prefix")
FLAGS = ["-std=c++20", "-O3", "-march=native", "-DNDEBUG"]
LIMIT = 10_000_000


def oracle(case, n):
    if case == "prefix":
        # Each element contributes to all subsequent prefix sums, itself included.
        return sum((k & 255) * (n - k) for k in range(n))
    if case == "dot":
        period = [i % 17 * (i % 23) for i in range(17 * 23)]
        cycles, tail = divmod(n, len(period))
        return cycles * sum(period) + sum(period[:tail])
    state = 1
    if case == "recurrence":
        for i in range(n):
            state = (48271 * state + i) % 2147483647
        return state
    # Incremental difference of squares checks the final histogram traversal.
    counts = [0] * 65536
    result = 0
    for _ in range(n):
        state = 48271 * state % 2147483647
        k = state & 65535
        old = counts[k]
        result += (2 * old + 1) * (k + 1)
        counts[k] = old + 1
    return result


def measure(command, expected=None):
    argv = list(map(str, command))
    with tempfile.TemporaryFile() as output:
        actions = [(os.POSIX_SPAWN_DUP2, output.fileno(), 1)]
        start = time.perf_counter_ns()
        pid = os.posix_spawnp(argv[0], argv, os.environ, file_actions=actions)
        _, status, usage = os.wait4(pid, 0)
        elapsed = time.perf_counter_ns() - start
        output.seek(0)
        stdout = output.read().strip()
    if status:
        raise RuntimeError(f"{argv} exited {os.waitstatus_to_exitcode(status)}: {stdout!r}")
    sample = dict(ns=elapsed, cpu_ns=round((usage.ru_utime + usage.ru_stime) * 1e9),
                  peak_rss_kib=usage.ru_maxrss)
    if expected is not None:
        if stdout != str(expected).encode():
            raise ValueError(f"{argv}: expected {expected}, got {stdout!r}")
        sample["output"] = int(stdout)
    return sample


def benchmark(case, compilers, args, directory):
    binaries = {}
    results = {}
    for lang, prefix in compilers.items():
        binary = directory / f"{case}-{lang}"
        source = HERE / f"{case}.{'cpp' if lang == 'cpp' else 'sg'}"
        command = [*prefix, str(source), "-o", str(binary)]
        build = measure(command)
        binaries[lang] = binary
        results[lang] = dict(command=command, build=build, binary_bytes=binary.stat().st_size,
                             checks=[], warmups=[], trials=[])

    sizes = sorted({0, 1, 2, 16, 17, 23, 390, 391, 392, 65535, 65536, 65537, args.size})
    answers = {n: oracle(case, n) for n in sizes}
    for n, expected in answers.items():
        for lang, binary in binaries.items():
            sample = measure([binary, n], expected)
            results[lang]["checks"].append(dict(size=n, **sample))
    order = list(binaries)
    # Reverse each pair of runs and rotate the first position between pairs.
    for phase, count in (("warmups", args.warmup), ("trials", args.trials)):
        for trial in range(count):
            for position, lang in enumerate(order):
                sample = measure([binaries[lang], args.size], answers[args.size])
                results[lang][phase].append(dict(position=position, **sample))
            order.reverse()
            if len(order) > 2 and trial % 2:
                order = order[1:] + order[:1]

    for lang, data in results.items():
        times = sorted(s["ns"] for s in data["trials"])
        data.update(median_ns=statistics.median(times),
                    median_cpu_ns=statistics.median(s["cpu_ns"] for s in data["trials"]),
                    p95_ns=times[math.ceil(len(times) * .95) - 1],
                    peak_rss_kib=max(s["peak_rss_kib"] for s in data["trials"]))
        print(f"{case} {lang}: median {data['median_ns']/1e6:.3f} ms, "
              f"CPU {data['median_cpu_ns']/1e6:.3f} ms, "
              f"p95 {data['p95_ns']/1e6:.3f} ms, RSS {data['peak_rss_kib']} KiB, "
              f"build {data['build']['ns']/1e6:.1f} ms, output {answers[args.size]}")
    entry = dict(expected=answers, languages=results)
    if "sang" in results:
        ratio = results["sang"]["median_ns"] / results["cpp"]["median_ns"]
        entry["sang_over_cpp"] = ratio
        print(f"{case} Sang/C++ {ratio:.4f}")
    if "baseline" in results:
        ratio = results["sang"]["median_ns"] / results["baseline"]["median_ns"]
        entry["sang_over_baseline"] = ratio
        print(f"{case} Sang/baseline {ratio:.4f}")
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=2_000_000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--cpp-only", action="store_true")
    comparison.add_argument("--baseline", type=Path, help="also measure an older sangc executable")
    parser.add_argument("--native", action="store_true", help="also measure sangc build --native")
    parser.add_argument("--max-ratio", type=float)
    parser.add_argument("--json", type=Path, default=ROOT / "target/parity/results.json")
    parser.add_argument("--cxx", default=os.getenv("CXX", "g++"))
    parser.add_argument("--sangc", type=Path, default=ROOT / "target/release/sangc")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux required for wait4 RSS units")
    if not 0 <= args.size <= LIMIT or args.trials < 1 or args.warmup < 1:
        parser.error(f"size must be 0..{LIMIT}, trials and warmup must be positive")
    if args.native and args.cpp_only:
        parser.error("--native needs a Sang comparison")
    if args.max_ratio is not None and (
            args.cpp_only or not math.isfinite(args.max_ratio) or args.max_ratio <= 0):
        parser.error("--max-ratio requires paired mode and a finite positive number")
    cxx = shutil.which(args.cxx)
    if not cxx:
        parser.error(f"missing C++ compiler: {args.cxx}")
    compilers = {"cpp": [cxx, *FLAGS]}
    if args.cpp_only:
        print("C++ baseline only. No Sang comparison.")
    else:
        for name, compiler in (("sang", args.sangc), ("baseline", args.baseline)):
            if compiler is None:
                continue
            if not os.access(compiler, os.X_OK) or not compiler.is_file():
                parser.error(f"missing executable {compiler}, build sangc first")
            compilers[name] = [str(compiler.resolve()), "v2", "build"]
        if args.native:
            compilers["sang_native"] = [*compilers["sang"], "--native"]
    files = [HERE / "run.py", HERE / "input.hpp", *HERE.glob("*.sg"), *HERE.glob("*.cpp")]
    if not args.cpp_only:
        files.append(args.sangc)
    if args.baseline:
        files.append(args.baseline)
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(), options=vars(args),
        platform=platform.platform(), python=platform.python_version(),
        cpu=next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                  if s.startswith("model name")), platform.machine()),
        affinity=sorted(os.sched_getaffinity(0)),
        initial_load=os.getloadavg(),
        cxx_version=subprocess.check_output([cxx, "--version"], text=True).strip(),
        sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        cases={})
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            report["cases"][case] = benchmark(case, compilers, args, Path(tmp))
    report["final_load"] = os.getloadavg()
    failed = []
    if args.max_ratio is not None:
        failed = [name for name, data in report["cases"].items()
                  if data["sang_over_cpp"] > args.max_ratio]
        report["failed_cases"] = failed
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"JSON: {args.json}")
    if failed:
        sys.exit(f"Sang/C++ median ratio exceeded {args.max_ratio}: {', '.join(failed)}")


if __name__ == "__main__":
    main()
