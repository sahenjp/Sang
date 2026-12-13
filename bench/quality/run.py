"""Linux quality checks for Sang. See README.md for measurement boundaries."""
import argparse
import json
import math
import os
import platform
import select
import signal
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SANG = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).absolute() / "release/sangc"
CC = os.getenv("CC", "cc")
CXX = os.getenv("CXX", "g++")


def oracle():
    # The product repeats every 17 * 23 elements.
    periods, tail = divmod(10_000_000, 17 * 23)
    return str(periods * sum(range(17)) * sum(range(23))
               + sum((i % 17) * (i % 23) for i in range(tail)))


def measure(command, timeout):
    """Wait on a pidfd so short runs avoid polling and wait4 retains per-child RSS."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter_ns()
        with subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True) as p:
            fd = os.pidfd_open(p.pid)
            try:
                expired = not select.select([fd], [], [], timeout)[0]
                if expired:
                    os.killpg(p.pid, signal.SIGKILL)
                _, status, usage = os.wait4(p.pid, 0)
                elapsed = time.perf_counter_ns() - start
                p.returncode = os.waitstatus_to_exitcode(status)
            finally:
                os.close(fd)
        out.seek(0)
        err.seek(0)
        return dict(ms=elapsed / 1e6, rss_kib=usage.ru_maxrss, code=p.returncode,
                    timeout=expired, stdout=out.read(4096).decode(errors="replace"),
                    stderr=err.read(4096).decode(errors="replace"))


def record(rows, phase, name, trial, command, expected=None, invalid=False):
    row = dict(phase=phase, name=name, trial=trial, command=list(map(str, command)))
    rows.append(row)
    try:
        row.update(measure(command, 60 if phase == "build" else 3 if invalid else 10))
    except OSError as exc:
        row["error"] = str(exc)
        return False
    diagnostics = (row["stderr"] + row["stdout"]).lower()
    if row["timeout"]:
        row["error"] = "timeout"
    elif row["code"] < 0:
        row["error"] = f"signal {-row['code']}"
    elif any(s in diagnostics for s in ("panic", "stack overflow", "segmentation fault")):
        row["error"] = "crash diagnostic"
    elif invalid:
        if row["code"] != 1 or not diagnostics.strip() or "usage:" in diagnostics:
            row["error"] = "expected rejection with diagnostic and exit 1"
    elif row["code"] != 0:
        row["error"] = f"exit {row['code']}"
    elif expected is not None and row["stdout"].strip() != expected:
        row["error"] = f"expected {expected}"
    return "error" not in row


def probe(rows, tmp, version, trials):
    v2 = version == "v2"
    cli = [SANG, "v2"] if v2 else [SANG]
    path = tmp / "probe.sg"
    valid = "fn main() i64 { 42 }" if v2 else "fn main():\n    println(42)"
    broken = {
        "truncated": "fn main(",
        "illegal": valid.replace("42", "@"),
        "delimiter": valid.replace("42", "(42"),
        "unknown": valid.replace("42", "missing_name"),
        "string": valid.replace("42", '"unfinished'),
        "utf8": valid.replace("42", "💥"),
    }
    path.write_text(valid + "\n", encoding="utf8")
    if not record(rows, "check", version, 0, [*cli, "check", path]):
        return  # Unsupported CLIs must never score as successful rejections.
    if v2:
        for trial in range(trials):
            record(rows, "jit_cold", version, trial, [*cli, "run", path], "42")
    for case, source in broken.items():
        path.write_text(source + "\n", encoding="utf8")
        record(rows, "malformed", version + "/" + case, 0, [*cli, "check", path],
               invalid=True)


def benchmark(rows, tmp, trials):
    commands = {
        "sang": [SANG, "build", ROOT / "examples/dot_product.sg"],
        "cpp": [CXX, "-std=c++17", "-O3", "-march=native", "-flto",
                "-funroll-loops", "-fwrapv", HERE.parent / "dot_product.cpp"],
        "rust": ["rustc", "-O", "-C", "target-cpu=native", "-C", "lto=fat",
                 HERE.parent / "dot_product.rs"],
    }
    names = list(commands)
    for trial in range(trials):
        built = []
        for name in names:
            binary = tmp / f"{name}-{trial}"
            if record(rows, "build", name, trial, [*commands[name], "-o", binary]):
                built.append((name, binary))
        for name, binary in built:
            record(rows, "native", name, trial, [binary], oracle())
            binary.unlink(missing_ok=True)
        names.append(names.pop(0))


def summarize(rows):
    groups = {}
    for r in rows:
        if r["phase"] in ("build", "native", "jit_cold") and "error" not in r:
            groups.setdefault(r["phase"] + "/" + r["name"], []).append(r)
    summary = {}
    for key, samples in groups.items():
        stats = {"n": len(samples)}
        for metric in ("ms", "rss_kib"):
            values = sorted(r[metric] for r in samples)
            stats["median_" + metric] = statistics.median(values)
            stats["p95_" + metric] = values[math.ceil(.95 * len(values)) - 1]
        summary[key] = stats
        print(key, stats)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    rows = []
    for name, tool in (("sang", SANG), ("cc", CC), ("cpp", CXX), ("rust", "rustc")):
        record(rows, "version", name, 0, [tool, "--version"])
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        probe(rows, tmp, "v1", args.trials)
        if args.v2:
            probe(rows, tmp, "v2", args.trials)
        benchmark(rows, tmp, args.trials)
    failures = [r for r in rows if "error" in r]
    report = dict(host=platform.platform(), python=platform.python_version(),
                  trials=args.trials, v2=args.v2, expected=oracle(), rows=rows,
                  summary=summarize(rows), failures=len(failures))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for r in failures:
        print("FAIL", r["phase"], r["name"], r["trial"], r["error"],
              r.get("stderr", "")[:200])
    print(sum(r["phase"] == "malformed" for r in rows), "malformed probes,",
          len(failures), "total failures.", args.output)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
