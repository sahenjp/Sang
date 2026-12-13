# Dynamic Sang v2 benchmark

The cases in the parent directory compile their trip counts into the program, so
a compiler may fold part of the work away and the measured numbers describe a
fixed workload. This suite passes the trip count and a seed on the command line
instead, so every implementation performs the same loop at run time and nothing
is constant-foldable.

## Cases

| Case | What it exercises |
| --- | --- |
| `call_loop` | Looped helper calls: `mix` calls `twice`, which calls `inc` twice, accumulated over `n` iterations |
| `dot_product` | Two `buffer(n, 0)` buffers filled from `n` and `seed`, then a dot product over a read-only slice |
| `effects` | A `State` effect that is performed twice per iteration (`get`, then `set`) with a handler that keeps `total` and resumes; the state depends on `seed` and evolves with the loop counter |

Each case has a `.sg`, `.cpp` and `.rs` file with the same algorithm, the same
arithmetic widths and the same output: the signed result of `main` followed by a
newline.

## Running

From the repository root:

```sh
cargo build --release --locked
python3 bench/v2/dynamic/run.py
```

The JSON report goes to stdout, the table goes to stderr. Selecting fewer trials,
pinning one CPU, comparing against an older compiler and enforcing a ratio limit:

```sh
python3 bench/v2/dynamic/run.py --trials 3
python3 bench/v2/dynamic/run.py --cpu 3 --trials 30 --json /tmp/sang-dynamic.json
python3 bench/v2/dynamic/run.py --case call_loop --baseline /path/to/older/sangc --max-ratio 1.10
python3 bench/v2/dynamic/run.py --case effects --scale 0.25
```

| Flag | Default | Effect |
| --- | --- | --- |
| `--sangc` | `target/release/sangc` | Compiler used for the `Sang AOT` column |
| `--baseline` | none | Second `sangc` binary (older sources); adds a `Sang AOT (baseline)` column built from the same `.sg` file |
| `--trials` | 20 | Timed passes over every implementation |
| `--warmups` | 1 | Untimed passes over every implementation before the trials |
| `--scale` | 1.0 | Multiplier applied to every case's `n` |
| `--case` | all | Run only this case; repeat the flag to select several |
| `--max-ratio` | none | Enforce a limit: exit 1 when `Sang AOT`'s wall median exceeds this multiple of any other implementation's wall median |
| `--cpu` | none | Run every child under `taskset -c CPU` |
| `--json` | none | Write the JSON report to this path instead of stdout |

No ratio limit is enforced unless `--max-ratio` is given, because a threshold
that is meaningful on one host is wrong on another; the run reports the ratios
and their verdict is `pass` unless a limit is set and breached. With a limit, a
run fails with exit status 1 and one `limits.violations` entry per breach, and
`Sang AOT` is compared against every other column, including the baseline when
`--baseline` is given.

## Exact build and optimization flags

| Implementation | Command |
| --- | --- |
| `Sang AOT` | `sangc v2 build bench/v2/dynamic/CASE.sg -o OUT` |
| `Sang AOT (baseline)` | `BASELINE v2 build bench/v2/dynamic/CASE.sg -o OUT` |
| `C++ -O3 -march=native` | `g++ -std=c++20 -O3 -march=native -DNDEBUG bench/v2/dynamic/CASE.cpp -o OUT` |
| `Rust rustc -O` | `rustc -O bench/v2/dynamic/CASE.rs -o OUT` |

`v2 build` lowers the optimized, re-verified MIR with Cranelift to an object file
and links it against the fixed runtime in `src/v2/runtime_native.c`; the linker
driver is `cc`, or `CC` when set. The MIR passes are the same ones `v2 run` uses:
constant folding, constant-branch and dead-block removal, unused pure-instruction
removal, and inlining of small non-recursive functions that touch only scalars.
Nothing in this suite disables them, and no case is handed a hint that the parent
suite's fixed operands would provide.

`rustc -O` is `-C opt-level=2`, matching the parent suite. `g++` runs at `-O3`.

## Semantics that are normalized

- **Wrapping arithmetic.** Sang wraps signed 64-bit add, subtract, multiply and
  negate. The C++ case performs each step in `std::uint64_t` and converts back
  (modular since C++20) instead of relying on undefined signed overflow; the Rust
  case uses `wrapping_add` and `wrapping_mul` instead of relying on `-O`
  disabling overflow checks. Both produce the same bits as Sang.
- **Signed division and remainder.** Sang checks division and remainder
  dynamically and traps on a zero divisor or on `INT64_MIN / -1`. No case can
  reach either: every divisor is `% 17`, `% 23`, or `seed % 50 + 50`, and every
  dividend is non-negative because `run.py` keeps `n` and `seed` non-negative.
- **Buffers.** `buffer(n, 0)` zero-initializes and is freed at scope exit, which
  matches `std::vector` value-initialization and `vec![0i64; n]`.
- **Effects.** The `State` handler keeps the state in the surrounding `mut total`
  and resumes, which the C++ and Rust cases model as a function taking
  `&mut total`. This is the cost model the language documentation states for a
  resumed `perform`: two calls and a load, no allocation and no continuation.

## Independent oracle

`run.py` computes the expected result for every `(case, n, seed)` with plain
Python loops over the same recurrence, wrapping each step to signed 64 bits. It
never consults the Sang, C++ or Rust programs. Before any timing, every
implementation is run once per pass and its output must equal the oracle value,
so a number cannot come from a binary that skips work, overflows differently, or
crashes. `tests/v2_dynamic_bench.rs` pins the same oracle values as constants and
checks the native `Sang AOT` build against them.

The oracle is deliberately written as the straightforward loop rather than as a
closed form, so it stays readable against the C++ and Rust sources. As a manual
cross-check, `call_loop(n, s)` equals `3 * n * (n - 1) / 2 + n * (4 * s + 6)`
when nothing wraps, which yields `50884500` for `n = 1000` and `s = 12345`.

## Measurement

- Every implementation is built once into a temporary directory; compilation is
  never timed.
- Timings are whole-process: argument parsing, allocation, the loop and output.
- `--warmups` untimed passes run first, then `--trials` timed passes. The order
  of implementations rotates after every pass, so no implementation is always
  first or always last while the host warms up or degrades.
- Reported per implementation: wall `min`, `median`, `p95`, `max` and the raw
  wall samples in trial order, plus CPU `min`, `median` and `p95` from
  `getrusage(RUSAGE_CHILDREN)`.
- `p95` is the nearest-rank percentile of the sorted samples.
- Ratios are `Sang AOT` wall median divided by the other column's wall median;
  above 1.0 means Sang is slower.

## JSON report

```text
schema          "sang-bench-v2-dynamic-1"
generated_at    UTC timestamp
host            platform, cpu count, pinned cpu
trials, warmups, scale
sources         the exact compiler flags used, per implementation
cases[]         case, arguments {n, seed}, expected (decimal string),
                implementations[label] {wall_*, cpu_*}, ratios[label]
limits          max_ratio and violations[{case, against, ratio, max_ratio}]
verdict         "pass" or "fail"
```

`expected` is a decimal string so results beyond 2^53 survive JSON round trips.

## One host's numbers, for scale

20 trials, no CPU pinning, x86-64 Linux, `g++ 16.2.1`, `rustc 1.100.1`. Wall
median in milliseconds, then `Sang AOT` divided by that column:

| Case | Sang AOT | C++ `-O3` | Rust `-O` | Sang / C++ | Sang / Rust |
| --- | --- | --- | --- | --- | --- |
| `call_loop` (n = 2000000) | 3.85 | 1.99 | 1.97 | 1.93x | 1.95x |
| `dot_product` (n = 2000000) | 44.73 | 28.51 | 27.72 | 1.57x | 1.61x |
| `effects` (n = 1000000) | 38.80 | 4.95 | 5.65 | 7.83x | 6.86x |

These are one machine's numbers, not a claim about the compiler in general. The
point of the suite is that they can be regenerated and compared, and that the
ratios are reproduced against an oracle-checked workload rather than a fixed one.

## Caveats

- **Auto-vectorization is not equal work.** LLVM at `-O3`/`-O` can vectorize the
  accumulation loops; Cranelift does not vectorize scalar loops. On the host
  above, rebuilding the C++ cases with `-fno-tree-vectorize` moved `call_loop`
  from 2.11 ms to 2.65 ms against `Sang AOT`'s 3.52 ms, so SIMD explains roughly
  a third of that gap and scalar code quality the rest. `dot_product` was
  unchanged by the same flag (28.5 ms to 27.8 ms), because its buffer contents
  are computed with `%` from the loop index; there the gap is scalar code
  quality plus bounds checks.
- **Bounds checks are not equal work.** The Sang `dot_product` keeps the runtime
  length, index and bounds checks that are part of the language's semantics.
  `std::vector` and `Vec` index without them in the C++ and Rust cases. That
  difference is deliberate: it measures the language as specified.
- **Handler dispatch is the dominant cost in `effects`.** Sang pushes one handler
  frame per `handle` and the `perform` path walks the frame chain, calls the
  dispatch function and resumes; the hand-written equivalents keep the state in
  a `mut`/`&mut` scalar and call it directly. The 7-8x gap there is the effect
  machinery at roughly 34 ns per iteration over two performs, not arithmetic.
  The generated code is not the same instruction sequence, so read this column as
  "what the documented cost model costs on this host".
- **Process startup is included.** In a short case, part of the wall time is
  dynamic linking and runtime setup rather than the loop. Compare with the
  `startup_floor` case in the parent directory before reading small differences.
- **`-march=native` makes the comparison machine-specific.** The C++ and Rust
  binaries use the host ISA, and so does Cranelift's lowering. Numbers from
  different hosts are not comparable; compare ratios, not milliseconds.
- **The effects case is deliberately stateful.** Its state is input dependent, so
  no implementation can hoist the loop out of the handler.
- **Timing is sensitive to the host.** Use `--cpu` to pin, and prefer the ratio
  against C++ and Rust on the same run over an absolute millisecond count. With
  `--trials 3` the medians swing by tens of percent; the default of 20 is the
  smallest count this suite is meant to be read at.

## Tests

```sh
cargo test --release --locked --test v2_dynamic_bench
```

The test builds each `.sg` case with the native backend and verifies its output
against the oracle values for `n = 0`, `1`, `1000` and the default `2000000`, and
checks that every case has its `.sg`, `.cpp`, `.rs`, `run.py` and this document.
