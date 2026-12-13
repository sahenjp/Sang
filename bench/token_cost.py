#!/usr/bin/env python3
"""Count output tokens for source, a function, and quoted edit arguments."""
import argparse
import shlex
from pathlib import Path

import tiktoken


def samples():
    # Each template takes a function name and a body expression.
    for language, header, function, main in (
        ("Sang-v2", "", "fn %s(a, b i64) i64 { %s }", "fn main() i64 { %s }"),
        ("Rust", "", "fn %s(a: i64, b: i64) -> i64 { %s }",
         "fn main() { std::process::exit(%s as i32); }"),
        ("C++", "#include <cstdint>\n",
         "std::int64_t %s(std::int64_t a, std::int64_t b) { return %s; }",
         "int main() { return %s; }"),
    ):
        target = function % ("add", "a + b")
        for name, depth in (("add", 0), ("chain", 12)):
            functions = [target]
            previous = "add"
            for i in range(1, depth + 1):
                wrapper = f"step{i}"
                functions.append(function % (wrapper, f"{previous}(a, b)"))
                previous = wrapper
            source = header + "\n".join([*functions, main % f"{previous}(20, 22)"]) + "\n"
            yield f"{name}/{language}", source, target, ["17", "3", "a + b"]


def read_case(parser, opts):
    try:
        data = opts.source.read_bytes()
        source = data.decode("utf-8")
    except (OSError, UnicodeError) as error:
        parser.error(str(error))
    target = opts.function
    if opts.span:
        start, end = opts.span
        if not 0 <= start < end <= len(data):
            parser.error("expected 0 <= START < END <= file size in bytes")
        try:
            target = data[start:end].decode("utf-8")
        except UnicodeDecodeError:
            parser.error("span must align with UTF-8 character boundaries")
    if target is not None and (not target.strip() or target not in source):
        parser.error("function must be nonblank text present in the source")
    return str(opts.source), source, target, opts.args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="UTF-8 file (default: examples)")
    parser.add_argument("args", nargs="*", metavar="ARG", help="literal ID REV EXPR")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--function", help="exact function text")
    group.add_argument("--span", nargs=2, type=int, metavar=("START", "END"),
                       help="zero-based byte offsets, end exclusive")
    opts = parser.parse_intermixed_args()
    if len(opts.args) not in (0, 3) or any(not s.strip() for s in opts.args):
        parser.error("supply all three nonblank arguments ID REV EXPR or omit them")
    if opts.source is None:
        if opts.function is not None or opts.span:
            parser.error("function selection requires a source path")
        print("Illustrative samples and arguments. Counts measured with tiktoken.")
        cases = list(samples())
    else:
        cases = [read_case(parser, opts)]

    print("encoding\tfull\tfunction\texpr\targs\toverhead\tsource")
    for name in ("o200k_base", "cl100k_base"):
        encoding = tiktoken.get_encoding(name)

        def count(text):
            return len(encoding.encode_ordinary(text))

        for label, source, target, args in cases:
            expr = count(args[2]) if args else None
            total = count(shlex.join(args)) if args else None
            print(name, count(source), count(target) if target else "-",
                  expr if args else "-", total if args else "-",
                  total - expr if args else "-", label, sep="\t")


if __name__ == "__main__":
    main()
