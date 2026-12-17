# Sang

Sang is a small statically typed language with its own compiler, written in Rust
with Cranelift for code generation and gimli for debug information. A program goes through a
lossless token CST, typed HIR and CFG MIR, and the same verified MIR is lowered
straight to machine code: `run` and `check` use the Cranelift JIT, while `build`
emits a target object and links it in process with an embedded freestanding
runtime. The result is a standalone x86-64 Linux ELF or Windows x64 console PE;
Linux outputs need no libc or dynamic loader, and Windows outputs import only
system-provided kernel32 functions. No translation unit is generated from the
program, and there is no garbage collector.

```sg
fn add(a, b i64) i64 { a + b }

fn main() i64 { add(20, 22) }
```

That program prints `42`.

## Start a project

With a compiler built from this checkout on your PATH, run these commands
in a directory where `hello` does not exist.

```sh
sangc new hello
cd hello
sangc run -- Ada          # Hello, Ada
sangc fmt --check
sangc check --all         # compile the app and test modules without running them
sangc test --list         # show test names without executing them
sangc test                # 2 passed, 0 failed
sangc build
./target/app Ada          # Hello, Ada
```

Edit `src/greeting.sg` to change the greeting. The application and tests
import the same function. See the [project guide](docs/projects.md) for
formatting, test discovery, JSON output and edits validated against the full
test suite. Try [wordcount](examples/v2/wordcount) for byte streams or
[stats](examples/v2/stats) for line input, growable buffers and parallel sums.

### Parallel reductions

```sg
fn square(x i64) i64 { x * x }

fn main() i64 { par_sum(0, 10, 4, square) }
```

This prints `285`. The caller and up to three additional workers share the
range. Use `par_sum_by(xs, 4, square)` to process values from a buffer.
The compiler checks the callback and all its direct callees before running
them. See [parallel sums](docs/v2.md#parallel-sums) and the
[comparison driver](bench/parallel/README.md).

## Build from source

Install stable Rust with Cargo. Building the compiler compiles its embedded
runtime for `x86_64-unknown-linux-gnu` and `x86_64-pc-windows-gnu`, so those two
Rust targets must be installed. They are needed only while building `sangc`;
running the compiled compiler does not invoke Rust, a C compiler, or a linker.
Run these from the repository root.

```sh
rustup target add x86_64-unknown-linux-gnu x86_64-pc-windows-gnu
cargo build --release
export PATH="$PWD/target/release:$PATH"
cargo run --release -- v2 run examples/v2/answer.sg          # JIT, prints 42
cargo run --release -- v2 check examples/v2/answer.sg        # type check and compile check
cargo run --release -- v2 build examples/v2/dot_product.sg -o dot
./dot 2000000
cargo run --release -- v2 build examples/v2/higher_order.sg -o higher_order.exe
cargo test --locked
```

By default an executable prints the integer result of `main` and exits with
status 0. Use `println` for explicit output and `exit` for a process status.
Runtime failures print a diagnostic and exit with status 1. An output
name ending in `.exe` selects a Windows x64 console PE. Any other name selects
an x86-64 Linux ELF unless `--target linux-x86_64` or
`--target windows-x86_64` explicitly overrides the inference. `check` is quiet
on success. Programs that read input take their integers from the command line
after `--` under the JIT, as in `v2 run examples/v2/dot_product.sg -- 1000`.

On x86-64 Linux targets, use `sangc v2 build -g app.sg -o app` (or `--debug`)
to include DWARF line tables for Sang sources and imports. Use
`addr2line -e app ADDRESS` with a linked code address. Debug builds skip MIR
optimization passes and disable Cranelift optimization to preserve statement
locations; this keeps breakpoints and unmapped machine-code ranges accurate, but
debug executables are larger and slower than default optimized builds.
Debug builds include local variable metadata for supported bindings. DWARF output is not implemented for
`windows-x86_64`; combining `-g` with that target is a compile error rather
than silently dropping debug information.

## Core design

### Canonical syntax, lossless front end

Indentation, comments and whitespace are tokens in the CST, so concatenating the
leaves reproduces the input exactly and `v2 fmt FILE` can print one canonical
layout without losing a byte of meaning. Types are `i64`, `bool`, `f64` and
immutable byte-string `str`, plus `buffer`/`[i64]` arrays, declared `struct`
and `enum` types, and `T` in generic code. Integer arithmetic wraps; integer
division and remainder are checked.

### Structural editing for agents

`v2 inspect FILE` prints a revision, declaration and body spans, and
expressions with structural IDs. Add `--fn NAME` to focus on one function.
Here is an excerpt from the two-function example.

```text
revision: 995a8ce48505e9eb
expr add:tail type=i64 kind=binary span=23..28 text=a + b
expr add:tail.l type=i64 kind=variable span=23..24 text=a
expr add:tail.r type=i64 kind=variable span=27..28 text=b
expr main:tail type=i64 kind=call span=48..59 text=add(20, 22)
expr main:tail.arg0 type=i64 kind=int span=52..54 text=20
expr main:tail.arg1 type=i64 kind=int span=56..58 text=22
```

`v2 patch FILE ID REV EXPR` replaces exactly that expression, re-parses,
type-checks, lowers and compile-checks the whole candidate, then prints it. The
input file changes only with `--write`. The compiler rejects stale revisions
and type errors. Formatting and comments do not change IDs. An edit is one
expression instead of one rewrite of the file.

```sh
REV=$(sangc v2 inspect example.sg | sed -n 's/^revision: //p')
sangc v2 patch example.sg add:tail "$REV" 'a * b' > candidate.sg
```

### Ownership and lifetime verification

Buffers are owned by one binding. `let b = a` is therefore a compile error, a
`[i64]` parameter is a read-only borrow for the duration of the call, and every
allocation is freed at the end of its scope. A dataflow pass over the MIR —
after optimization, not only after type checking — proves each allocation is
freed exactly once and that no borrow outlives its owner; a violation is a
compiler error rather than undefined behaviour.

```text
$ sangc v2 run moved.sg
moved.sg:9:17: cannot copy or move buffer binding moved
```

### Zero-heap algebraic effects

```sg
effect Counter { op bump(n i64) i64 }

fn add_one() i64 !Counter { perform Counter::bump(1) }

fn main() i64 {
    mut total = 0;
    mut i = 0
    while i < 3 {
        handle {
            add_one()
        } with {
            Counter::bump(n) => { total = total + n; resume(total) }
        }
        i = i + 1
    }
    total
}
```

This prints `3`. `handle` puts one frame on its own stack and links it into the
handler chain; `perform` walks that chain and calls a dispatch function generated
for that operation, which calls the arm directly. No heap, no continuation
capture, no indirect call: a resumed `perform` costs two calls and a load. An arm
either ends in `resume(value)`, returning to the performing expression, or
produces a value directly and abandons the rest of the block. Captured `mut`
bindings are written back, so handler state is visible after the block. Call
sites in functions that never `perform` pay nothing.

That is the protocol for a handler a `perform` can only find at run time. When
the innermost handler of the performed effect is provably in the same function,
the compiler emits neither the chain walk nor the frame: effectful helpers are
inlined until their `perform` sites sit inside the caller's `handle` blocks, the
`perform` calls the arm directly, and a resuming arm is inlined at the site. The
frame is only kept when a dynamic dispatch of its effect is still reachable, when
an arm aborts or escapes, or when the generated shape is not recognised.

### Generics with monomorphization

```sg
fn id<T>(x T) T { x }

struct Box<T> { val T }

enum Maybe<T> { Some(T), None }

fn unwrap_or<T>(m Maybe<T>, fallback T) T {
    match m {
        Maybe::Some(value) => value
        Maybe::None => fallback
    }
}
```

Type arguments are inferred from arguments and each concrete combination gets
its own checked function body, struct layout and enum layout before codegen, so
the JIT and a built binary run identical code.

### struct, enum and match

Fields are read and written with `p.x` and assigned with `p.x = 30`; enums carry
positional payloads and `match` destructures them exhaustively.

```sg
enum Shape { Circle(i64), Rect(i64, i64), Empty }

fn area(s Shape) i64 {
    match s {
        Shape::Circle(r) => r * r * 3,
        Shape::Rect(w, h) => w * h,
        Shape::Empty => 0,
    }
}
```

### extern "C"

```sg
extern "C" fn labs(x i64) i64

fn main() i64 { labs(-42) }
```

Declared symbols must resolve before the program runs, so a missing or mistyped
library function is a compile or link error instead of a failure at the first
call. Built executables are freestanding rather than linked to libc, so `build`
does not provide arbitrary dynamic extern-C resolution. It resolves the small
freestanding compatibility set embedded in the runtime (`memcpy`, `memmove`,
`memset`, `memcmp`, `bcmp`, `strlen`, `abs`, `labs`, `strcmp`, `puts`, and
`getpid`) and reports any other referenced symbol as
`unresolved extern C symbol NAME`. Unused declarations are allowed.
Calls count as references even in unreachable functions or branches removed
by optimization. The host-powered JIT
can resolve additional host symbols for `run` and `check`, so those commands
can accept an extern program that the standalone `build` backend explicitly
rejects.

### Multi-file programs

A file may `import "math.sg"`; imports are resolved relative to the importing
file, merged before type checking, and diagnostics keep per-file positions.
`build` refuses an output path that resolves to one of its own inputs.

### Two backends, one MIR

Verified MIR is optimized first: small non-recursive scalar functions are
inlined, then effectful helpers up to a larger 48-instruction limit so their
`perform` sites land inside the caller's `handle` blocks, constants are folded,
constant branches and the blocks they disable are removed, unused pure
instructions are dropped and SSA values are compacted. A `perform` whose
innermost handler is statically visible is resolved to a direct call, a handler
frame that nothing can dispatch dynamically is elided, and a counted affine
accumulation loop is rewritten into its closed form. The optimized program is
verified again with the same checks, ownership included, so a rewrite cannot
introduce unchecked MIR. Inlining a callee that owns a `handle` shifts the unwind
target recorded by its `HandlerEnter` with the splice and retargets the copy's
abort to the handler active at the call site, so an abort still leaves through
the right frame. The JIT and the object emitter share one Cranelift lowering,
which is why `v2 run` and `v2 build` print the same result for every example.

## Benchmarks

### Fixed-workload record from 5cd09d8

The table in this section is a historical record: every figure below was
measured at commit `5cd09d8`, before the optimizations described in [What changed
since 5cd09d8](#what-changed-since-5cd09d8), and the prose around it describes
the compiler as it was at that commit. It is kept as a record of that commit, not
as a description of the current backend. Current numbers
belong to the dynamic suite in
[bench/v2/dynamic](bench/v2/dynamic/README.md): it passes the trip count and a
seed on the command line so nothing is constant-foldable, checks every
implementation against an independent Python oracle before timing anything, and
reports wall and CPU medians against C++, Rust and an optional older `sangc`
build given with `--baseline`.

`bench/v2/run.py` builds every implementation of a case once, checks that all of
them print the same result, discards a warm-up, then times 25 rotating runs of
each command. The table is the 5cd09d8 measurement: it reports the smallest child
CPU time (`user + sys`) of those runs. CPU time is used because the host was also
running other work (load average above 40 on 16 threads), which moved wall time
by up to 30% between runs while CPU time stayed within about 10% across repeats.
Every figure covers a whole process, including argument parsing, allocation,
initialization and printing. Compilation is excluded except in the JIT column,
where the compiler runs inside the timed process, so its compile time is listed
separately.

Host: Ryzen 7 5700X (8 cores, 16 threads), Linux, GCC 16.2.1, rustc 1.100.1,
Cranelift 0.138. C++ is `g++ -std=c++20 -O3 -march=native`; Rust is `rustc -O`.

| Program | Sang AOT | Sang JIT | C++ | Rust |
|---|---:|---:|---:|---:|
| `twice`/`inc` call chain, 2M iterations | 3.08 ms | 5.75 ms | 1.71 ms | 1.69 ms |
| Dot product, 2M elements | 38.56 ms | 44.26 ms | 25.21 ms | 24.90 ms |
| `Counter` effect resumed, 1M iterations | 17.54 ms | 25.78 ms | 1.83 ms | 1.80 ms |

The JIT spends 2.51, 2.90 and 3.21 ms compiling those three programs before it
runs them. An empty `main` costs 1.35 ms (Sang AOT), 2.24 ms (Sang JIT), 1.39 ms
(C++) and 1.64 ms (Rust) by the same protocol; that is process startup, and it is
why the first row compresses a larger difference than its totals suggest.

MIR inlining is worth the most on that row. The same compiler built with the
inliner disabled — one constant, everything else identical — takes 13.58 ms
there instead of 3.08 ms, so inlining turns 12.2 ms of work into 1.7 ms, about
seven times faster.

The call chain is also the clearest scalar-versus-vector case. Run for 20M
iterations to get startup out of the way, the 5cd09d8 build takes 20.4 ms, C++
1.3 ms and Rust 1.6 ms: about 1.0 ns per iteration against 0.07 ns, because gcc
and LLVM turn the loop into vector code and Sang emits one scalar add chain per
iteration. The dot product shows the same gap with checked access on top. In that
build every `a[i]` was a call to a bounds-checked runtime helper, so the whole
program cost 19 ns per element against 13 ns for the C++ version, which gcc
vectorizes and which is then memory-bound. The current backend applies the
runtime's exact bounds condition inline and only calls the helper on the failure
path, so that per-element figure describes the old lowering rather than this one.

The effect row compares real dispatch with a hand-written equivalent. The 5cd09d8
build paid about 16 ns per resumed `perform` because the handler chain was walked
and dispatched at run time; the same loop in Sang without effects took 0.9 ms for
1M iterations, and the C++ and Rust versions inline the operation away entirely.
That was the cost of the dynamic path. It is not what the current compiler emits
for this shape, because a `perform` whose innermost handler is in the same
function now calls the arm directly and usually needs no frame at all; the
section below says what is left of that cost and when.

### What changed since 5cd09d8

Three optimizations landed after the table above. Each one is a pattern match
with a stated limit, and each keeps the slower general path for whatever it does
not match, so none of them is a blanket guarantee about generated code.

**Checked numeric lowering.** The compiler can prove a buffer access safe
when it knows the allocation length and the full range of the index. Otherwise
it checks accesses inline and routes failures to the runtime diagnostic.
For division and remainder by positive constants, powers of two use shifts
or masks and other divisors use a multiply-high and shift. The compiler
omits sign correction when it proves the dividend nonnegative. Checked MIR
preserves zero-divisor and overflow diagnostics at the original operation.

**Affine loop reduction.** After inlining, a zero-based counted loop whose body
is a pure wrapping update `acc = acc + a*i + b` is replaced by the closed form
`acc + a*(n*(n-1)/2) + b*n mod 2^64`, where the triangular factor halves the even
one of `n` and `n-1`, so the division is exact and cannot trap. Signed `i64`
arithmetic is a ring modulo 2^64, so the identity holds for any seed, coefficient,
overflow and trip count up to `i64::MAX`. The body may be a chain of
single-predecessor blocks, which is exactly what a loop that called pure helpers
looks like once they are inlined. The rewrite is only attempted when the bound is
invariant, the index starts at zero and steps by one, the body has exactly one
accumulator update and no other mutation, call, trap, alias or exit, no value of
the replaced region is read outside it, and the chain stays within 64 blocks, 256
instructions, 64 monomials and 8 invariant factors per monomial. A loop that does
not match stays a loop and keeps its original cost.

**Direct effect handling.** Within one function the handler stack is exactly the
lexically enclosing `handle` blocks, because a callee unlinks its frames before
it returns. Effectful helpers up to 48 MIR instructions are therefore inlined so
their `perform` sites land inside the caller's `handle` blocks; a `perform` whose
innermost handler is provably in the same function calls that arm directly,
without the runtime lookup, the unhandled-effect branch or the site comparison;
and an arm that can only `resume` loses its pending and tag checks, small ones
being inlined into the perform site so the resumed value never round-trips
through the frame. A frame then leaves the runtime stack entirely when nothing
reachable can dispatch its effect dynamically and only its capture slots read it,
with stored captures moving to a plain local and never-stored ones staying SSA
values. The full protocol, frame included, is kept when a `perform` can only
reach the handler at run time (typically the handler sits in a caller), when an
arm aborts or escapes, or when the generated shape is not recognised. "Two calls
and a load per resumed `perform`" describes that retained path, not every
`handle`.

To put a number on the difference rather than only describe it: on the host the
5cd09d8 table was taken on (Ryzen 7 5700X, GCC 16.2.1, rustc 1.100.1),
`python3 bench/v2/dynamic/run.py --trials 20` reports wall medians of 1.26 ms for
`call_loop` against 1.46 ms for C++ and 1.45 ms for Rust, 6.76 ms for
`dot_product` against 22.82 and 21.88, and 4.23 ms for `effects` against 3.92 and
4.30. Those are one run of one machine over the dynamic workloads, not the fixed
workloads of the table above, so read the ratios inside the run; `--baseline` is
what compares two `sangc` builds on the same host in the same run.

Source size matters when a model writes the program, so here are the same three
files as characters and as tokens (tiktoken 0.14.0; `o200k_base` counts, and
`cl100k_base` differs by at most two tokens).

| Program | Sang | C++ | Rust |
|---|---:|---:|---:|
| Call chain | 67 tokens / 178 chars | 111 / 323 | 80 / 213 |
| Dot product | 120 / 291 | 264 / 781 | 160 / 404 |
| Effects | 111 / 392 | 147 / 488 | 118 / 393 |

Reproduce the static record with `python3 bench/v2/run.py`, or add
`--sangc-noninline PATH` to a compiler built with inlining disabled for the
inlining row. Token counts come from `uv run --offline --with tiktoken python
bench/v2/tokens.py`. For current numbers, build and run the dynamic suite:

```sh
cargo build --release --locked
python3 bench/v2/dynamic/run.py            # table on stderr, JSON on stdout
python3 bench/v2/dynamic/run.py --baseline /path/to/older/sangc --trials 20
```

The suite needs `g++` and `rustc` with their usual host linkers for the reference
programs. Sang links its own x86-64 Linux ELF executables in process. The suite
checks every implementation against a Python oracle before timing it.

## Limits

- Scalars are `i64`, `bool` and `f64`; `str` values are immutable byte
  sequences and cannot contain NUL.
- Buffers hold `i64` only, cannot be copied, moved to another binding, replaced
  or returned. A mutable owner can grow or shrink. Indexed accesses are
  range-checked unless the compiler proves them safe.
- Effects carry `i64` values, arms capture `i64` bindings, and `resume` is
  one-shot and immediate: an arm cannot suspend the caller.
- Parallelism is limited to synchronous numeric reductions. Lambdas cannot
  capture their environment. There is no `break`, `continue` or trait system.
- Each source file supports 1 MiB and 16,384 meaningful tokens. Each declaration
  has a 1,024-token budget. Expression nesting is limited to 256 levels.
- Signed division and remainder are checked; addition, subtraction,
  multiplication and negation wrap in two's complement.
- The affine loop rewrite and the static handler resolution are structural
  pattern matches. A loop or a `perform` that does not match keeps its general
  form, so "closed form" and "direct call" are properties of the matched shapes,
  not of the language.

## Development

```sh
cargo fmt --check
cargo test --locked
cargo test --release --locked --test v2_dynamic_bench   # needs g++ and rustc
```

Examples live in [examples/v2](examples/v2); the design notes and the exact
ownership and limit rules are in [docs/v2.md](docs/v2.md) and
[docs/v2-limits.md](docs/v2-limits.md).
