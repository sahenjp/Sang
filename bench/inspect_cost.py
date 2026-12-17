#!/usr/bin/env python3
"""Measure inspect stdout context cost for a known function, not model accuracy.

Totals count one full-file response per function query. For cached tokens use
uv run --offline --with tiktoken python bench/inspect_cost.py --tokens
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def load_encoding():
    # uv's offline flag alone does not prevent a cold tiktoken download.
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("--tokens requires cached o200k_base data")

    sys.addaudithook(offline)
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


def inspect(sangc, path, *args):
    return subprocess.run(
        [sangc, "v2", "inspect", path, *args], stdout=subprocess.PIPE, check=True
    ).stdout


def cases(sangc, path):
    full = inspect(sangc, path)
    lines = full.splitlines(keepends=True)
    revision = lines[0].split() if lines else []
    if len(revision) != 2 or revision[0] != b"revision:":
        raise ValueError(f"{path}: missing or invalid revision")
    functions = {}
    for line in lines[1:]:
        match = re.fullmatch(rb"item (\S+) kind=fn span=(\d+)\.\.(\d+)\n", line)
        if match:
            name, start, end = match.groups()
            if name in functions:
                raise ValueError(f"{path}: duplicate function {name!r}")
            functions[name] = int(start), int(end)
    if not functions:
        raise ValueError(f"{path}: missing function declarations")

    for name, (start, end) in functions.items():
        function = name.decode()
        prefixes = (b"item " + name + b" kind=fn ", b"body " + name + b":body ", b"expr ")
        subset = []
        for line in lines[1:]:
            if line.startswith(prefixes[:2]):
                subset.append(line)
            elif line.startswith(b"expr "):
                span = re.search(rb" span=(\d+)\.\.(\d+) text=", line)
                if not span:
                    raise ValueError(f"{path}: missing expression span")
                left, right = map(int, span.groups())
                if start <= left < right <= end:
                    subset.append(line)
        if not all(any(line.startswith(p) for line in subset) for p in prefixes):
            raise ValueError(f"{path} {function}: incomplete full inspection")
        selected = inspect(sangc, path, "--fn", function)
        if selected != lines[0] + b"".join(subset):
            raise ValueError(f"{path} {function}: revision or function records differ")
        details = inspect(sangc, path, "--fn", function, "--json")
        brief = inspect(sangc, path, "--fn", function, "--brief")
        expected = []
        for line in subset:
            if line.startswith(b"expr "):
                record = re.match(rb"expr (\S+) type=(.+?) kind=(\S+) span=(\d+)\.\.(\d+) text=", line)
                if not record:
                    raise ValueError(f"{path}: malformed expression")
                expr, ty, kind, left, right = record.groups()
                expected.append([expr.decode(), ty.decode(), kind.decode(), int(left), int(right)])
        data = json.loads(details)
        if data.pop("expressions") != expected or data != json.loads(brief):
            raise ValueError(f"{path} {function}: structured inspection lost records")
        if (not data["ok"] or data["revision"] != revision[1].decode()
                or data["span"] != [start, end]
                or data["source"].encode() != path.read_bytes()[start:end]
                or [r[0] for r in data["items"]] != [function, function + ":body"]):
            raise ValueError(f"{path} {function}: revision, declaration, or source differs")
        yield function, (full, selected, details, brief)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sangc", type=Path, default=ROOT / "target/release/sangc", metavar="PATH")
    parser.add_argument("--tokens", action="store_true", help="also count cached o200k_base tokens")
    args = parser.parse_args()
    paths = sorted((ROOT / "bench/v2/dynamic").glob("*.sg"))
    if not paths:
        parser.error("no bench/v2/dynamic/*.sg inputs")
    paths.extend(ROOT / "examples/v2" / name for name in ("fib.sg", "struct_point.sg"))
    modes = ["full", "selected", "json", "brief"]
    columns = [f"{mode}_bytes" for mode in modes]
    rows = []
    try:
        encoding = load_encoding() if args.tokens else None
        if encoding:
            columns.extend(f"{mode}_o200k_base" for mode in modes)
        for path in paths:
            for name, outputs in cases(args.sangc.resolve(), path):
                counts = [len(data) for data in outputs]
                if encoding:
                    counts.extend(len(encoding.encode_ordinary(data.decode()))
                                  for data in outputs)
                rows.append((path.relative_to(ROOT), name, *counts))
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    print("file", "function", *columns, sep="\t")
    for row in rows:
        print(*row, sep="\t")
    print("TOTAL", "-", *(sum(column) for column in list(zip(*rows))[2:]), sep="\t")


if __name__ == "__main__":
    main()
