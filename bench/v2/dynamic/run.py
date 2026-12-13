#!/usr/bin/env python3
"""Reproducible, size-dynamic benchmark for Sang v2 against C++ and Rust.

The fixed-size cases in `bench/v2` compile their trip counts and operands into
the program. This suite takes both from the command line, `arg(0)` for the count
and `arg(1)` for the seed, so every implementation has to do the work at run
time: no bound or operand is constant-foldable, and no compiler can collapse the
loop into its closed form. Each case exists in three languages of
implementation:

    call_loop    looped helper calls folded into one accumulation
    dot_product  two buffers filled from the arguments, then a dot product
    effects      a stateful algebraic effect whose state evolves per iteration

Every implementation is built once and must print exactly the value produced by
the independent Python oracle below, so a fast number cannot come from a program
that quietly does less work.

The suite requires `g++`, `rustc` and a linker driver (`cc`, or `CC`) on PATH,
because it builds the reference C++ and Rust programs from the same sources as
the Sang one, and refuses to run when one of them is missing.

Usage, from the repository root:

    cargo build --release --locked
    python3 bench/v2/dynamic/run.py
    python3 bench/v2/dynamic/run.py --rust-native      # rustc -C target-cpu=native

The JSON document with wall medians and p95 goes to stdout; the human-readable
table goes to stderr, so `--json` is only needed to redirect the data. See
`bench/v2/dynamic/README.md` for the exact flags, the normalization rules and
the caveats that bound what the numbers mean.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

CPP_FLAGS = ("-std=c++20", "-O3", "-march=native", "-DNDEBUG")
RUST_FLAGS = ("-O",)
RUST_NATIVE_FLAGS = ("-O", "-C", "target-cpu=native")

REQUIRED_TOOLS = ("g++", "rustc")

CANDIDATE = "Sang AOT"
BASELINE = "Sang AOT (baseline)"

# (case, n, seed). Defaults keep one pass per implementation short enough that
# a 20-trial run stays in the minute range while the work still dominates
# process startup.
CASES = (
    ("call_loop", 2_000_000, 12_345),
    ("dot_product", 2_000_000, 12_345),
    ("effects", 1_000_000, 12_345),
)

MASK = (1 << 64) - 1


def column_label(tool, flags):
    """Labels a column from the flags that can change the generated code.

    `-std` and `-DNDEBUG` pick a language revision and drop assertions that no
    case has; the remaining flags are the ones a reader has to weigh.
    """
    tuning = [
        flag for flag in flags if flag != "-DNDEBUG" and not flag.startswith("-std=")
    ]
    return f"{tool} {' '.join(tuning)}"


CPP_LABEL = column_label("C++", CPP_FLAGS)
RUST_LABEL = column_label("Rust rustc", RUST_FLAGS)
RUST_NATIVE_LABEL = column_label("Rust rustc", RUST_NATIVE_FLAGS)


def wrap(value):
    """Wraps an integer to signed 64 bits, as Sang arithmetic does."""
    value &= MASK
    return value - (1 << 64) if value >> 63 else value


def oracle_call_loop(n, seed):
    total = 0
    for i in range(n):
        x = wrap(i + seed)
        once = wrap(x + 1)
        twice = wrap(once + 1)
        total = wrap(total + wrap(wrap(twice * 3) + seed))
    return total


def oracle_dot_product(n, seed):
    a = [wrap(i + seed) % 17 for i in range(n)]
    b = [wrap(wrap(i * 3) + seed) % 23 for i in range(n)]
    total = 0
    for i in range(n):
        total = wrap(total + wrap(a[i] * b[i]))
    return total


def oracle_effects(n, seed):
    # `step` reads the state, adds the loop counter, and stores the result
    # modulo k; the handler's state is written back between iterations.
    k = seed % 50 + 50
    total = seed
    for i in range(n):
        total = wrap(total + (i + 1)) % k
    return total


ORACLES = {
    "call_loop": oracle_call_loop,
    "dot_product": oracle_dot_product,
    "effects": oracle_effects,
}


def percentile(ordered, fraction):
    """Nearest-rank percentile of an already sorted list."""
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def run_child(argv, cpu_pin):
    """Runs one command once and returns (cpu ms, wall ms, trimmed stdout)."""
    prefix = ["taskset", "-c", str(cpu_pin)] if cpu_pin is not None else []
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = perf_counter()
    completed = subprocess.run(
        [*prefix, *map(str, argv)], capture_output=True, text=True
    )
    wall_ms = (perf_counter() - start) * 1000.0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_ms = (
        (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    ) * 1000.0
    if completed.returncode != 0:
        sys.exit(
            f"{' '.join(map(str, argv))} failed with {completed.returncode}\n"
            f"{completed.stderr}"
        )
    return cpu_ms, wall_ms, completed.stdout.strip()


def compile_to(argv):
    """Runs one compiler invocation, failing loudly with its diagnostics."""
    completed = subprocess.run([*map(str, argv)], capture_output=True, text=True)
    if completed.returncode != 0:
        sys.exit(
            f"{' '.join(map(str, argv))} failed with {completed.returncode}\n"
            f"{completed.stderr}"
        )


def digest(path):
    """SHA-256 of a file, so a report names the exact binary it measured."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def first_line(text):
    """First non-empty line of a tool's output, or None."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return None


def probe_version(binary):
    """First line of what `binary --version` prints, or None if it prints none.

    A probe that fails is not an error: every record also carries the SHA-256,
    which identifies a build whose `--version` this suite cannot read. `stderr`
    is read as well, because some compilers answer there.
    """
    try:
        completed = subprocess.run(
            [str(binary), "--version"], capture_output=True, text=True
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return first_line(completed.stdout) or first_line(completed.stderr)


def tool_record(tool, sysroot=False):
    """Resolved path, SHA-256 and version line of a tool found on PATH."""
    found = shutil.which(tool)
    if found is None:
        return None
    binary = Path(found).resolve()
    # `found` rather than `binary`: a rustup shim answers `rustc --version` with
    # the rustc version only when it is invoked under its own name. The hash is
    # of the compiler the shim actually runs, which `--print sysroot` names; that
    # flag is rustc-only, so it is probed only when `sysroot` asks for it.
    version = probe_version(found)
    if sysroot:
        completed = subprocess.run(
            [found, "--print", "sysroot"], capture_output=True, text=True
        )
        if completed.returncode == 0 and completed.stdout.strip():
            candidate = Path(completed.stdout.strip()) / "bin" / tool
            if candidate.is_file():
                binary = candidate.resolve()
    return {"path": str(binary), "sha256": digest(binary), "version": version}


def sang_record(path, role):
    """Identity of one sangc build: resolved path, SHA-256 and `--version` line.

    `sangc --version` prints the crate version and takes the flag only as the
    whole command line, which is how it is probed here. A build whose probe
    prints nothing keeps its SHA-256 and gains a `version_note`, so a report
    always names both the candidate and the baseline by hash.
    """
    binary = Path(path).resolve()
    version = probe_version(binary)
    record = {
        "role": role,
        "path": str(binary),
        "sha256": digest(binary),
        "version": version,
    }
    if version is None:
        record["version_note"] = (
            "sangc --version printed nothing; the sha256 identifies the build"
        )
    return record


def case_sources(name):
    """Digests of the three sources of one case, so a report pins its code."""
    return {
        f"{name}.{extension}": digest(HERE / f"{name}.{extension}")
        for extension in ("sg", "cpp", "rs")
    }


def build(name, directory, sangc, baseline, rust_native):
    """Builds every implementation of one case and returns their commands."""
    commands = {}
    sang_binary = directory / f"{name}.sang.out"
    compile_to([sangc, "v2", "build", HERE / f"{name}.sg", "-o", sang_binary])
    commands[CANDIDATE] = [sang_binary]
    if baseline is not None:
        baseline_binary = directory / f"{name}.sang-baseline.out"
        compile_to(
            [baseline, "v2", "build", HERE / f"{name}.sg", "-o", baseline_binary]
        )
        commands[BASELINE] = [baseline_binary]
    cpp_binary = directory / f"{name}.cpp.out"
    compile_to(["g++", *CPP_FLAGS, HERE / f"{name}.cpp", "-o", cpp_binary])
    commands[CPP_LABEL] = [cpp_binary]
    rust_binary = directory / f"{name}.rs.out"
    compile_to(["rustc", *RUST_FLAGS, HERE / f"{name}.rs", "-o", rust_binary])
    commands[RUST_LABEL] = [rust_binary]
    if rust_native:
        native_binary = directory / f"{name}.rs-native.out"
        compile_to(
            ["rustc", *RUST_NATIVE_FLAGS, HERE / f"{name}.rs", "-o", native_binary]
        )
        commands[RUST_NATIVE_LABEL] = [native_binary]
    return commands


def with_arguments(commands, arguments):
    """Appends the case arguments every implementation reads from `arg(n)`."""
    return {
        label: [*command, *(str(argument) for argument in arguments)]
        for label, command in commands.items()
    }


def require_non_negative(name, n, seed):
    """Rejects arguments the oracle and the implementations all assume are sane.

    Sang's `arg(n)` accepts a sign while the hand-written implementations reject
    one, and Python's `%` is not the C-family remainder, so negatives are refused
    here, before any implementation is spawned. Every C++ and Rust case carries
    the same guard for the same reason; see `bench/v2/dynamic/README.md`.
    """
    if n < 0:
        sys.exit(f"{name}: n must not be negative, got {n}")
    if seed < 0:
        sys.exit(f"{name}: seed must not be negative, got {seed}")


def case_arguments(name, n, seed, scale):
    """Applies `--scale` to a case's trip count and validates the pair.

    The product is truncated toward zero, so a scale below one rounds `n` down;
    when it rounds to 0 the case still runs and must print the zero-iteration
    result.
    """
    scaled = int(n * scale)
    require_non_negative(name, scaled, seed)
    return scaled, seed


def measure(commands, expected, trials, warmups, cpu_pin):
    """Warms up, then times `trials` passes rotating the implementation order."""
    labels = list(commands)
    wall_samples = {label: [] for label in labels}
    cpu_samples = {label: [] for label in labels}
    wanted = str(expected)

    def one_pass(record):
        for label in labels:
            cpu_ms, wall_ms, text = run_child(commands[label], cpu_pin)
            if text != wanted:
                sys.exit(
                    f"{label}: printed {text!r}, the oracle expects {wanted!r}"
                )
            if record:
                wall_samples[label].append(wall_ms)
                cpu_samples[label].append(cpu_ms)
        # Rotate so a host that degrades partway through a run does not always
        # penalize the same implementation.
        labels.append(labels.pop(0))

    for _ in range(warmups):
        one_pass(False)
    for _ in range(trials):
        one_pass(True)

    summary = {}
    for label in commands:
        walls = sorted(wall_samples[label])
        cpus = sorted(cpu_samples[label])
        summary[label] = {
            "wall_min_ms": round(walls[0], 3),
            "wall_median_ms": round(statistics.median(walls), 3),
            "wall_p95_ms": round(percentile(walls, 0.95), 3),
            "wall_max_ms": round(walls[-1], 3),
            "wall_samples_ms": [round(value, 3) for value in wall_samples[label]],
            "cpu_min_ms": round(cpus[0], 3),
            "cpu_median_ms": round(statistics.median(cpus), 3),
            "cpu_p95_ms": round(percentile(cpus, 0.95), 3),
        }
    return summary


def ratios_of(summary):
    """Candidate wall median divided by every other implementation's."""
    if CANDIDATE not in summary:
        return {}
    candidate = summary[CANDIDATE]["wall_median_ms"]
    return {
        label: round(candidate / stats["wall_median_ms"], 4)
        for label, stats in summary.items()
        if label != CANDIDATE
    }


def print_table(name, n, seed, expected, trial_count, summary, ratios, limit):
    print(
        f"\n# {name}: n={n} seed={seed}, prints {expected}, {trial_count} timed runs",
        file=sys.stderr,
    )
    # A long column label such as `Rust rustc -O -C target-cpu=native` sets the
    # width, so the numbers stay in one column whichever columns are selected.
    ratio_labels = [f"Sang AOT / {label}" for label in ratios]
    width = max(len("implementation"), *map(len, summary), *map(len, ratio_labels)) + 2
    header = (
        f"{'implementation':{width}} {'wall min':>9} {'wall med':>9} "
        f"{'wall p95':>9} {'cpu med':>9}"
    )
    print(header, file=sys.stderr)
    for label, stats in summary.items():
        print(
            f"{label:{width}} {stats['wall_min_ms']:9.2f} "
            f"{stats['wall_median_ms']:9.2f} {stats['wall_p95_ms']:9.2f} "
            f"{stats['cpu_median_ms']:9.2f}",
            file=sys.stderr,
        )
    for label, ratio in ratios.items():
        suffix = "" if limit is None else f"  (limit {limit:.2f}x)"
        print(f"{'Sang AOT / ' + label:{width}} {ratio:9.3f}x{suffix}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sangc", default=str(ROOT / "target/release/sangc"))
    parser.add_argument(
        "--baseline",
        default=None,
        help="path to another sangc binary built from older sources; adds a column",
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="multiplier applied to every n; the product is truncated toward "
        "zero, so a small scale rounds n down and can reach 0",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=[name for name, _, _ in CASES],
        help="run only this case; repeat to select several",
    )
    parser.add_argument(
        "--max-ratio",
        type=float,
        default=None,
        help="enforce a limit: exit 1 when Sang AOT's wall median exceeds this "
        "multiple of another implementation's; omitted means report ratios only",
    )
    parser.add_argument(
        "--cpu", type=int, default=None, help="pin every child to this CPU index"
    )
    parser.add_argument(
        "--rust-native",
        action="store_true",
        help="add a second Rust column built with -C target-cpu=native, matching "
        "the C++ column's -march=native; the plain rustc -O column stays",
    )
    parser.add_argument(
        "--json", default=None, help="write the JSON report here instead of stdout"
    )
    args = parser.parse_args()

    if args.trials < 1:
        sys.exit("--trials must be at least 1")
    if args.warmups < 0:
        sys.exit("--warmups must not be negative")
    if not math.isfinite(args.scale) or args.scale <= 0:
        sys.exit("--scale must be a finite positive number")
    if args.max_ratio is not None and (
        not math.isfinite(args.max_ratio) or args.max_ratio <= 0
    ):
        sys.exit("--max-ratio must be a finite positive number")
    missing = [tool for tool in REQUIRED_TOOLS if shutil.which(tool) is None]
    if missing:
        sys.exit(
            f"missing required tool(s): {', '.join(missing)}; this suite builds the "
            "reference C++ and Rust implementations from the same sources, so both "
            "compilers must be on PATH (see bench/v2/dynamic/README.md)"
        )
    if args.cpu is not None and shutil.which("taskset") is None:
        sys.exit("--cpu needs taskset")
    if not Path(args.sangc).is_file():
        sys.exit(f"{args.sangc} does not exist; run cargo build --release --locked")
    if args.baseline is not None and not Path(args.baseline).is_file():
        sys.exit(f"{args.baseline} does not exist")

    selected = [
        case for case in CASES if args.case is None or case[0] in args.case
    ]
    report = {
        "schema": "sang-bench-v2-dynamic-2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpus": os.cpu_count(),
            "pinned_cpu": args.cpu,
        },
        "parameters": {
            "trials": args.trials,
            "warmups": args.warmups,
            "scale": args.scale,
            "rust_native": args.rust_native,
            "max_ratio": args.max_ratio,
        },
        "toolchain": {
            "sangc": sang_record(args.sangc, "candidate"),
            "baseline_sangc": (
                sang_record(args.baseline, "baseline") if args.baseline else None
            ),
            "cpp": {
                **tool_record("g++"),
                "flags": " ".join(CPP_FLAGS),
                "label": CPP_LABEL,
            },
            "rust": {
                **tool_record("rustc", sysroot=True),
                "flags": " ".join(RUST_FLAGS),
                "label": RUST_LABEL,
            },
            "rust_native": (
                {
                    "flags": " ".join(RUST_NATIVE_FLAGS),
                    "label": RUST_NATIVE_LABEL,
                    "note": "same rustc binary as `rust`, one extra codegen flag",
                }
                if args.rust_native
                else None
            ),
            "linker": tool_record(os.environ.get("CC") or "cc"),
            "sang_build": "sangc v2 build FILE -o OUT (Cranelift native lowering, "
            "verified MIR optimization, linked against src/v2/runtime_native.c)",
        },
        "cases": [],
        "limits": {"max_ratio": args.max_ratio, "violations": []},
    }

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name, n, seed in selected:
            n, seed = case_arguments(name, n, seed, args.scale)
            commands = with_arguments(
                build(name, directory, args.sangc, args.baseline, args.rust_native),
                (n, seed),
            )
            expected = ORACLES[name](n, seed)
            summary = measure(
                commands, expected, args.trials, args.warmups, args.cpu
            )
            ratios = ratios_of(summary)
            print_table(
                name, n, seed, expected, args.trials, summary, ratios, args.max_ratio
            )
            for label, ratio in ratios.items():
                if args.max_ratio is not None and ratio > args.max_ratio:
                    report["limits"]["violations"].append(
                        {
                            "case": name,
                            "against": label,
                            "ratio": ratio,
                            "max_ratio": args.max_ratio,
                        }
                    )
            report["cases"].append(
                {
                    "case": name,
                    "arguments": {"n": n, "seed": seed},
                    "expected": str(expected),
                    "sources": case_sources(name),
                    "implementations": summary,
                    "ratios": ratios,
                }
            )

    report["verdict"] = "fail" if report["limits"]["violations"] else "pass"
    document = json.dumps(report, indent=2, sort_keys=False)
    if args.json is not None:
        Path(args.json).write_text(document + "\n", encoding="utf-8")
        print(f"\n# wrote {args.json}", file=sys.stderr)
    else:
        print(document)
    if report["limits"]["violations"]:
        for violation in report["limits"]["violations"]:
            print(
                f"ratio limit: {violation['case']} is "
                f"{violation['ratio']:.3f}x {violation['against']}, "
                f"limit {violation['max_ratio']:.2f}x",
                file=sys.stderr,
            )
        sys.exit(1)


if __name__ == "__main__":
    main()
