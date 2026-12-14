"""CLI for compiling Japanese natural-language instructions into Sang v2 code.

Security note: this CLI performs pure offline parsing and structured template
emission only. It never executes untrusted user input or invokes external
commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

try:
    from .parser import DEFAULT_WEIGHTS_PATH, ParseError, SemanticParser
except ImportError:  # pragma: no cover - direct script execution fallback
    from parser import DEFAULT_WEIGHTS_PATH, ParseError, SemanticParser


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="nl_to_sang",
        description="Compile a Japanese natural-language instruction into canonical Sang v2 (.sg) code.",
    )
    ap.add_argument(
        "prompt",
        nargs="?",
        help="Japanese instruction text. Use '-' or --stdin to read from standard input.",
    )
    ap.add_argument(
        "--stdin",
        action="store_true",
        help="Read the Japanese instruction from standard input.",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write generated Sang v2 source code to FILE instead of stdout.",
    )
    ap.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help=f"Path to portable model weights JSON (default: {DEFAULT_WEIGHTS_PATH.name}).",
    )
    ap.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print structured JSON result (intent, args, confidence, code) to stdout.",
    )
    ap.add_argument(
        "--explain",
        action="store_true",
        help="Print parse metadata (intent, args, confidence, top predictions) to stderr.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.stdin or args.prompt == "-":
        prompt = sys.stdin.read().strip()
    elif args.prompt is not None:
        prompt = args.prompt
    else:
        ap.error("Provide a Japanese prompt argument or pass --stdin.")
        return 2

    try:
        parser = SemanticParser.from_file(args.weights)
        result = parser.parse(prompt)
    except ParseError as exc:
        if args.as_json:
            payload = {
                "ok": False,
                "error_category": exc.category,
                "error": str(exc),
                "details": exc.details,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"error [{exc.category}]: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.as_json:
            print(json.dumps({"ok": False, "error_category": "runtime_error", "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.explain:
        meta = {
            "intent": result.intent,
            "args": list(result.args),
            "reversed_order": result.reversed_order,
            "confidence": round(result.confidence, 4),
            "margin": round(result.margin, 4),
            "order_probability": None if result.order_probability is None else round(result.order_probability, 4),
            "top_predictions": [[k, v] for k, v in result.top_predictions],
        }
        print(json.dumps(meta, ensure_ascii=False), file=sys.stderr)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.sang_code, encoding="utf-8")

    if args.as_json:
        payload = {
            "ok": True,
            "intent": result.intent,
            "args": list(result.args),
            "reversed_order": result.reversed_order,
            "confidence": round(result.confidence, 4),
            "margin": round(result.margin, 4),
            "order_probability": None if result.order_probability is None else round(result.order_probability, 4),
            "top_predictions": [[k, v] for k, v in result.top_predictions],
            "code": result.sang_code,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.output is None:
        sys.stdout.write(result.sang_code)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
