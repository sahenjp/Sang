# Sang 0.1.0

Sang is an experimental statically typed language with indentation-based blocks
and left-to-right pipelines. Its dependency-free Rust compiler emits C11 and
calls a native C compiler. There is no garbage collector.

```sg
fn scale(x i64, factor i64) -> i64:
    return x * factor

fn main():
    21 |> scale(2) |> println
```

The pipeline passes each result as the next call's first argument. This program
prints `42`.

## Quickstart

Install stable Rust with Cargo and GCC or Clang. Run from the repository root.

```sh
cargo build --release
export PATH="$PWD/target/release:$PATH"
sangc --version
sangc run examples/hello.sg
sangc check examples/fib.sg
sangc build examples/dot_product.sg -o dot
./dot
cargo test
```

`check` stops after type checking. Both `build` and `run` use `cc` by default.
Set `CC=clang` to select Clang. The flags `-O3 -march=native -fwrapv` target
the build machine and give signed addition, subtraction and multiplication
wrapping semantics. Rebuild for a different CPU.

## Language

- Indent blocks with spaces. Use one statement per line and `#` for comments.
  Lines support up to 128 tokens and 128 spaces of indentation.
- Bind immutable values with `let` and writable ones with `mut`. Scalars are
  `i64`, `f64`, `bool` and `str`. Numeric types never mix implicitly.
- Functions are pure by default. Only `main` and functions declared with
  `!io` can call `print`, `println` or other I/O functions. I/O functions
  return no value. See [hello](examples/hello.sg).
- Use `if` with optional `else`, `while` and half-open ranges such as
  `for i in 0..len(a):`. Value-returning functions require an explicit
  `return` on every path. See [Fibonacci](examples/fib.sg).
- Create numeric arrays with `[1, 2, 3]` or `buffer(n, 0.0)` directly in
  the outer block of `main`. Pass them as read-only slices of type `[i64]`
  or `[f64]`. Indexing checks bounds. Arrays cannot be rebound, aliased
  through another binding or returned. They are freed when `main` finishes.
  See [dot product](examples/dot_product.sg).

The supported tagged types are `Option<i64>` with `some(x)` and `none()`,
and `Result<i64, str>` with `ok(x)` and `err(message)`. Test them with
`is_some` or `is_ok`, read a value with `unwrap_or(value, fallback)`, or
read an error with `error_or(result, fallback)`. General generics are outside
this release.

## Benchmarks

Run `python3 bench/run_bench.py` with Python 3, GCC, G++ and Rust installed.
The script checks every native result, discards one warm-up and reports the
median of five runs in rotating order. Wall time includes process startup,
allocation, initialization and output. Compilation is excluded.

Sample on a Ryzen 7 5700X with GCC 16.2.1 and rustc 1.100.1, using native CPU
tuning for all three compilers, G++ at `-O3` and Rust at `-O`.

| Program | Sang | C++ | Rust | Output |
|---|---:|---:|---:|---:|
| Recursive fib(42) | 292.66 ms | 269.79 ms | 482.76 ms | 267914296 |
| 10 million i64 pairs | 79.12 ms | 99.60 ms | 77.34 ms | 879999047 |

C++ led on Fibonacci and Rust led on the dot product in this run. Results
depend on the host, compiler and workload.

Source size below counts complete files as **characters / estimated pieces**.
The heuristic splits letters into groups of up to four, digits into groups of
up to three, and counts each punctuation mark and newline once. It ignores
other whitespace. Actual model token counts depend on the tokenizer.
Python is included only in the source comparison.

| Program | Sang | C++ | Rust | Python |
|---|---:|---:|---:|---:|
| Fibonacci | 125 / 55 | 178 / 88 | 137 / 68 | 95 / 44 |
| Dot product | 293 / 131 | 446 / 217 | 345 / 169 | 153 / 80 |
