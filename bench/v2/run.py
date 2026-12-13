#!/usr/bin/env python3
"""Compare Sang v2 with C++ and Rust on the same three programs.

Every implementation of a case is built once, verified to print the same result,
and then run whole, from process start to exit, so the numbers include argument
parsing, allocation, initialization and output. Compilation is excluded, except
that `sangc v2 run` compiles the program in the same process that it executes,
so its compile-only time is measured separately.

Two timings are reported per command: the child's CPU time (`user + sys`) and
its wall time. CPU time is the number to compare, because it excludes time the
scheduler gave to other processes; wall time is reported only to show what a
whole process costs when the host is otherwise busy.

Usage, from the repository root:

    cargo build --release
    python3 bench/v2/run.py

`--sangc-noninline PATH` adds a column built from the same sources with MIR
inlining disabled, which isolates the inliner on the call-heavy program.
"""
import argparse
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

CASES = (
    ("call_loop", ()),
    ("dot_product", ("2000000",)),
    ("effects", ()),
)


def time_child(argv, cpu_pin):
    """Runs one command once and returns (cpu ms, wall ms, stdout)."""
    prefix = ["taskset", "-c", str(cpu_pin)] if cpu_pin is not None else []
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = perf_counter()
    completed = subprocess.run([*prefix, *map(str, argv)], capture_output=True, text=True)
    wall = (perf_counter() - start) * 1000.0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime) * 1000.0
    if completed.returncode != 0:
        sys.exit(
            f"{' '.join(map(str, argv))} failed with {completed.returncode}\n"
            f"{completed.stderr}"
        )
    return cpu, wall, completed.stdout


def compile_all(argv):
    """Runs one compiler invocation, failing loudly on an error."""
    with tempfile.TemporaryFile() as err:
        completed = subprocess.run(
            [*map(str, argv)], stdout=subprocess.DEVNULL, stderr=err
        )
        if completed.returncode != 0:
            err.seek(0)
            sys.exit(
                f"{' '.join(map(str, argv))} failed with {completed.returncode}\n"
                f"{err.read().decode(errors='replace')}"
            )


def build(name, directory, sangc, sangc_noninline):
    """Builds every implementation of one case and returns commands to run."""
    binary = directory / name
    commands = {}
    sang_aot = binary.with_suffix(".sang.out")
    compile_all([sangc, "v2", "build", HERE / f"{name}.sg", "-o", sang_aot])
    commands["Sang AOT"] = [sang_aot]
    commands["Sang JIT"] = [sangc, "v2", "run", HERE / f"{name}.sg"]
    if sangc_noninline:
        sang_noinline = binary.with_suffix(".sang-noinline.out")
        compile_all([
            sangc_noninline,
            "v2",
            "build",
            HERE / f"{name}.sg",
            "-o",
            sang_noinline,
        ])
        commands["Sang AOT, inlining off"] = [sang_noinline]
    cpp = binary.with_suffix(".cpp.out")
    compile_all([
        "g++",
        "-std=c++20",
        "-O3",
        "-march=native",
        "-DNDEBUG",
        HERE / f"{name}.cpp",
        "-o",
        cpp,
    ])
    commands["C++ -O3 -march=native"] = [cpp]
    rust = binary.with_suffix(".rs.out")
    compile_all(["rustc", "-O", HERE / f"{name}.rs", "-o", rust])
    commands["Rust rustc -O"] = [rust]
    return commands


def with_arguments(commands, args):
    """Appends the case arguments; only the JIT separates them with `--`."""
    resolved = {}
    for label, command in commands.items():
        if label == "Sang JIT":
            command = [*command, "--", *args] if args else command
        else:
            command = [*command, *args]
        resolved[label] = command
    return resolved


def measure(commands, runs, cpu_pin):
    """Warms up once, then times `runs` rotating trials of every command."""
    labels = list(commands)
    expected = None
    samples = {label: ([], []) for label in labels}
    for trial in range(runs + 1):
        for label in labels:
            elapsed_cpu, elapsed_wall, output = time_child(commands[label], cpu_pin)
            text = output.strip()
            if expected is None:
                if not text:
                    sys.exit(f"{label}: empty output")
                expected = text
            elif text != expected:
                sys.exit(f"{label}: printed {text!r}, expected {expected!r}")
            if trial:
                samples[label][0].append(elapsed_cpu)
                samples[label][1].append(elapsed_wall)
        # Rotate so a degraded phase of the host does not favour one command.
        labels.append(labels.pop(0))
    summary = {
        label: (
            min(cpus),
            statistics.median(cpus),
            min(walls),
            statistics.median(walls),
        )
        for label, (cpus, walls) in samples.items()
    }
    return expected, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sangc", default=str(ROOT / "target/release/sangc"))
    parser.add_argument(
        "--sangc-noninline",
        default=None,
        help="sangc built with MIR inlining disabled, added as an extra column",
    )
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument(
        "--cpu", type=int, default=None, help="pin every child to this CPU index"
    )
    args = parser.parse_args()
    for tool in ("g++", "rustc"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} is required")

    header = (
        f"{'case and implementation':34} {'cpu min':>8} {'cpu med':>8} "
        f"{'wall min':>9} {'wall med':>9}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name, case_args in CASES:
            commands = with_arguments(
                build(name, directory, args.sangc, args.sangc_noninline), case_args
            )
            expected, summary = measure(commands, args.runs, args.cpu)
            compile_cpu = min(
                time_child([args.sangc, "v2", "check", HERE / f"{name}.sg"], args.cpu)[0]
                for _ in range(args.runs)
            )
            print(f"\n# {name}: prints {expected}, {args.runs} timed runs")
            print(header)
            for label, (cm, cmed, wm, wmed) in summary.items():
                print(f"{label:34} {cm:8.2f} {cmed:8.2f} {wm:9.2f} {wmed:9.2f}")
            print(f"{'JIT compile only':34} {compile_cpu:8.2f}")

        # An empty main in each language shows how much of a short run is
        # process startup rather than the benchmarked work.
        floors = with_arguments(
            build("startup_floor", directory, args.sangc, None), ()
        )
        print(f"\n# startup floor: empty main, cpu min over {args.runs} runs")
        for label, command in floors.items():
            print(f"{label:34} {min(time_child(command, args.cpu)[0] for _ in range(args.runs)):8.2f}")


if __name__ == "__main__":
    main()
