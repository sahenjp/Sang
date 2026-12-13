# Output token counts

Run from the repository root with Python 3.9+ and cached copies of tiktoken
and both encoding data files. No compiler is required. The offline flag
applies to uv. On a cold cache, tiktoken itself may download encoding data.

```sh
uv run --offline --with tiktoken python bench/token_cost.py
```

## Illustrative programs, measured counts

The `add` examples compute 20 + 22 with a named 64-bit integer function.
The `chain` examples insert 12 forwarding functions between main and add.
Each function occupies one line with a final LF. C++ includes its header.
Rust uses an explicit process exit to return 42. The Sang v2 example is:

```sg
fn add(a, b i64) i64 { a + b }
fn main() i64 { add(20, 22) }
```

Measured with tiktoken 0.14.0. Each pair gives `o200k_base / cl100k_base`.
The selected function is always `add`, excluding its line ending.

| Language | Full add | Full chain | Function |
| --- | ---: | ---: | ---: |
| Sang v2 | 29 / 29 | 257 / 257 | 15 / 15 |
| Rust | 41 / 41 | 329 / 329 | 20 / 20 |
| C++ | 45 / 44 | 405 / 404 | 27 / 27 |

All rows use the same hypothetical edit arguments `17 3 'a + b'`.
Both encodings count 3 tokens for the raw expression and 8 for the arguments,
including 5 tokens of overhead. The IDs are illustrative. The script neither
looks up revisions nor checks that a language supports the edit. These counts
describe only the displayed output formats and fixtures. They exclude input
context, tool definitions, retries, runtime and pricing.

## Measure a file

Use the intended final source and pass the literal ID, revision and expression
from the edit. Preserve leading zeros and quote shell arguments as needed.
For example, with the two-line sample above saved as `add.sg`:

```sh
uv run --offline --with tiktoken python bench/token_cost.py add.sg 17 3 'a + b' --function 'fn add(a, b i64) i64 { a + b }'
uv run --offline --with tiktoken python bench/token_cost.py add.sg 17 3 'a + b' --span 0 30
```

- `full` counts the complete UTF-8 file, preserving CRLF and trailing whitespace.
- `function` counts an exact substring or a zero-based byte range with an
  exclusive end. Both endpoints must fall on UTF-8 character boundaries.
- `expr` counts the raw expression. `args` counts Python's `shlex.join` of
  the three values, including spaces and POSIX shell quoting. The executable,
  subcommand, file path and any JSON envelope are excluded.
- `overhead` is `args - expr`. The tokenizer sees each complete string, so
  token boundaries can change when values are joined.

Omit the argument triple or function selection to skip those columns (`-`).
Put `--` before the positional arguments for values starting with a dash.
Special-token strings in source are treated as ordinary text.
