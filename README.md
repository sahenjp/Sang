# Sang 1.0.0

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

Install stable Rust (1.89 or later) with Cargo and GCC or Clang with LTO support.
Run from the repository root.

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
Set `CC=clang` to select Clang. Native builds use
`-O3 -march=native -flto -funroll-loops -fwrapv`. Signed addition, subtraction
and multiplication wrap. Rebuild for a different CPU. For floating-point
reductions that tolerate reassociation, append `--fast-math` to `run` or
`build`. This enables `-ffast-math` for the entire program and can change
rounding, signed zero, infinity and NaN behavior. It is off by default.

## Diagnostics and function patches

`sangc check --json file.sg` writes one JSON object to stdout. Success exits
with 0 and prints `{"ok":true,"diagnostics":[]}`. Failure exits with 1 and
reports the first error. Lines start at 1, with `null` for errors without a
source location.

```json
{"ok":false,"diagnostics":[{"severity":"error","file":"file.sg","line":4,"message":"use after move: a"}]}
```

Replace a complete function by name, keeping surrounding source intact.
This example works in Bash or Zsh.

```sh
cp examples/hello.sg greeting.sg
sangc patch greeting.sg --fn greet --code $'fn greet(name str) !io:\n    println(name)'
sangc run greeting.sg
```

The replacement must define exactly one function of the same name. The
compiler checks the resulting program before writing. It edits the file in
place, moving the following bytes only when the function changes size.
Validation failures leave the file unchanged. The write is not crash-atomic.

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

### Generic functions

```sg
fn id<T>(x T) -> T:
    return x

fn first<T>(xs [T]) -> T:
    return xs[0]

fn main():
    let a = [2.5, 3.0]
    first(a) |> id |> println
    42 |> id |> println
```

The compiler infers type parameters from arguments. Each distinct combination
gets one checked, concrete function, also used by recursive calls. Generic
bodies are type checked when instantiated. Use `T` for scalar or tagged values,
`[T]` for read-only numeric slices and `<T, U>` for multiple parameters.
Repeated uses of a parameter must agree.

The supported tagged types are `Option<i64>` with `some(x)` and `none()`,
and `Result<i64, str>` with `ok(x)` and `err(message)`. Test them with
`is_some` or `is_ok`, read a value with `unwrap_or(value, fallback)`, or
read an error with `error_or(result, fallback)`.

### Array ownership and views

```sg
fn main():
    mut a = buffer(3, 0)
    a[1] = 42
    let b = a
    let view = slice(b, 1, 3)
    println(view[0])
```

- Allocate numeric arrays with `[1, 2, 3]` or `buffer(n, 0.0)` in the outer
  block of `main`. Each allocation is freed once when `main` finishes.
- Binding `let b = a` transfers ownership. Using `a` again is a compile error,
  including after a branch that may have moved it. A loop cannot repeatedly
  move an outer binding.
- Passing an array to a function taking `[i64]` or `[f64]` borrows it for
  the call. See [dot product](examples/dot_product.sg).
- Bind read-only views with `let v = borrow(a)` or `let v = slice(a, start, end)`.
  Views prevent writes and moves of the owner until the end of their block.
  Arrays and views cannot be returned. Index and half-open slice bounds are
  checked at runtime.

## Benchmarks

Run `python3 bench/run_bench.py` with Python 3, GCC, G++ and Rust installed.
The script checks every native result, discards one warm-up and reports the
median of five runs in rotating order. Wall time includes process startup,
allocation, initialization and output. Compilation is excluded.

Sample on a Ryzen 7 5700X with GCC 16.2.1 and rustc 1.100.1, using native CPU
tuning for all three compilers, G++ at `-O3` and Rust at `-O`.

| Program | Sang | C++ | Rust | Output |
|---|---:|---:|---:|---:|
| Recursive fib(42) | 1.61 ms | 259.45 ms | 466.92 ms | 267914296 |
| 10 million i64 pairs | 27.63 ms | 86.13 ms | 66.02 ms | 879999047 |

Sang had the lowest median for both programs in this run. The Fibonacci
programs perform different amounts of work. For pure `i64 -> i64` functions
whose final return combines two self-calls, Sang caches completed results for
arguments 0 through 255. The C++ and Rust implementations use plain recursion.
These timings cover each program from start to finish.

Sang emits inline functions, restricted pointers and a GCC `ivdep` hint for
independent indexed stores. On Linux it requests transparent huge pages for
large arrays when supported. The dot product uses integer arithmetic.
Performance depends on the host, compiler, memory configuration and workload.

Source size below counts complete files as **characters / estimated pieces**.
The heuristic splits letters into groups of up to four, digits into groups of
up to three, and counts each punctuation mark and newline once. It ignores
other whitespace. Actual model token counts depend on the tokenizer.
Python is included only in the source comparison.

| Program | Sang | C++ | Rust | Python |
|---|---:|---:|---:|---:|
| Fibonacci | 125 / 55 | 178 / 88 | 137 / 68 | 95 / 44 |
| Dot product | 293 / 131 | 446 / 217 | 345 / 169 | 153 / 80 |
