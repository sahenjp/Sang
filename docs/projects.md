# Developing a Sang project

Build the compiler from [this checkout](../README.md#build-from-source) and put
`target/release` on your PATH. From a directory where `hello` does not exist,
run the following commands.

```sh
sangc new hello
cd hello
sangc run -- Ada
sangc test
sangc build
./target/app Ada
```

Both runs print `Hello, Ada`. The standalone executable needs no Sang compiler
or source files. The generated project has no manifest or dependency download.

| Path | Purpose |
| --- | --- |
| `src/main.sg` | Application entry point with argument handling and output |
| `src/greeting.sg` | Shared library code |
| `tests/greeting.sg` | Two tests that import the library |
| `target/app` | Default native build output, ignored by Git |

## Change a function and test it

In `src/greeting.sg`, change `"Hello, "` to `"Hi, "`. Run `sangc test` to
see the two assertions fail. Update the two expected strings in
`tests/greeting.sg`, then run the checks below from the project root.

```sh
sangc fmt --write
sangc fmt --check
sangc check
sangc test --filter unicode
sangc test
sangc run -- 世界
```

The last command prints `Hi, 世界`. Rebuild with `sangc build` to update the
standalone executable. Use `sangc build -g` for a Linux debug build or
`sangc build -o hello.exe` to emit a Windows x64 console executable.

- `fmt` and `fmt --check` list files needing changes and exit nonzero if any
  differ. `fmt --write` parses all `.sg` files under `src/` and `tests/`
  before replacing changed files individually.
- `check` validates the entry point and its transitive imports. For a separate
  module, use `sangc v2 check --lib src/greeting.sg`.
- `check --all` also compiles each `tests/*.sg` root with its imports and
  validates test signatures. It does not run the tests. With `--json`, the
  report includes the number of roots checked and the first diagnostic
  from each failing root. A project without a tests directory is valid.
- `test` discovers `tests/*.sg` in sorted order. Run one file with
  `sangc test tests/greeting.sg`. The optional filter matches a substring of
  the function name. An empty selection fails.
- `sangc test --list --filter unicode` prints matching `file::name` entries
  without compiling or running test bodies. Add `--json` for an array of
  `file` and `name` pairs under `tests`. Discovery checks syntax and test
  signatures. Use `check --all` to catch type errors and missing imports.

A test is a parameterless, non-generic function named `test_*` returning
`bool`, with no declared effects. A test file can import helpers and must
omit `main`. This test checks a byte only when the string has a byte to read.

```sg
fn starts_with_a(text str) bool {
    str_len(text) > 0 && str_byte_at(text, 0) == 65
}

fn test_prefix() bool {
    starts_with_a("Ada") && !starts_with_a("") && !starts_with_a("Bob")
}
```

Each test runs in a separate JIT process with closed stdin and a 10-second
timeout. A false result, a trap, or a timeout fails that case. The runner
continues with later cases and retains up to 8 KiB of diagnostic output per
case. Test trusted code only. Process isolation provides no filesystem sandbox.

## Automate an edit

Inspect the function in a freshly created project and preview a replacement
using its current revision. This shell example leaves the file unchanged.

```sh
info=$(sangc v2 inspect src/greeting.sg --fn greeting)
printf '%s\n' "$info"
rev=$(printf '%s\n' "$info" | awk '/^revision:/ { print $2 }')
sangc v2 patch --json src/greeting.sg greeting:tail.arg0 "$rev" '"Hi, "'
```

Add `--write` to apply the validated edit. Use `--test` to compile the app
and run project tests against a temporary candidate before writing.
A change to the greeting alone will fail the original tests. This equivalent
rewrite passes in a fresh project and returns a compact JSON receipt.

```sh
sangc v2 patch --brief --test --write src/greeting.sg greeting:tail "$rev" \
  'str_concat("Hello,", str_concat(" ", name))'
```

Run this from the project root. The target must be used by the app or a
test root. Missing tests, a failed check or a stale revision prevent the
write. Tests run real code, so their own external effects can persist.
`--brief` omits the full rewritten file. Use `inspect --brief` for a
function's source and item IDs or `inspect --json` for expression IDs too.

The revision covers imports.
Inspect again after a change, and check the application and its tests because
a library check only sees its dependencies. See [structural IDs](v2.md#inspection-structural-ids-and-revision)
for batch edits and expression paths.

```sh
sangc check --json
sangc test --json
sangc run --json -- Ada
sangc build --json
```

Each command emits one JSON document with an `ok` boolean. Compiler failures
include `diagnostics` with file, line, column and byte span. A completed test
suite reports `passed`, `failed` and a `tests` array of file, name, result
and error. An invalid selection has an `error` and an empty `tests` array.

After the program runs, `run --json` includes `exit_code`, `stdout` and
`stderr`, even on failure. A stream containing invalid UTF-8 uses a byte array
named `stdout_bytes` or `stderr_bytes`. Termination by signal yields a null
exit code. The command returns status 1 for failed runs. Omit `--json` to
stream output directly and propagate the program's own exit status.

## Try the word counter

From the repository root, use the [word-count project](../examples/v2/wordcount)
to count LF bytes, words and bytes. Words are separated by ASCII space or
bytes 9 through 13. The program counts UTF-8 input in bytes.

```sh
cd examples/v2/wordcount
sangc test
printf 'one two\nthree\n' | sangc run -- -
sangc build
./target/app src/main.sg
```

The pipe prints `2 3 14`. Use `-` to stream arbitrary bytes, including NUL.
The file path uses `read_file`, which loads the whole file and rejects NUL.
File errors go to stderr with status 1. Incorrect usage returns status 2.

## Summarize a stream of integers

From the repository root, try the [statistics project](../examples/v2/stats).
It reads one signed decimal integer per line, accepts LF or CRLF and handles
a final line without a newline.

```sh
cd examples/v2/stats
sangc check --all
sangc test
printf '8\n-2\n3' | sangc run -- 4
sangc build
printf '8\n-2\n3' | ./target/app 4
```

Both commands print `count=3 sum=9 min=-2 max=8`. The optional worker count
defaults to 1 and must be between 1 and 64. The program stores all integers
in memory. It uses a parallel sum when the minimum, maximum and count prove
the sum fits in i64. Otherwise it tracks signed overflow so later values
can cancel earlier overflows. Empty input, invalid lines and an out-of-range
final sum return status 1. Invalid command-line usage returns status 2.

## Find matching lines

From the repository root, run the [lines example](../examples/v2/lines)
to select lines containing a literal substring.

```sh
cd examples/v2/lines
sangc check --all
sangc test
printf 'London\n東京駅\n京都駅' | sangc run -- 駅
```

The output preserves the original line endings, including a missing final
newline. An empty pattern selects every line. Matching is case-sensitive.
The program exits with status 2 for incorrect usage and 1 for input errors.
