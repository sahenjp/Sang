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

## Requirements

The suite builds the reference implementations itself, so it needs:

| Tool | Why |
| --- | --- |
| `python3` (3.8 or newer) | Runs `run.py`; the oracle is plain Python |
| `g++` with C++20 | Builds every `.cpp` case, located on `PATH` |
| `rustc` | Builds every `.rs` case, located on `PATH` |
| `cc`, or `$CC` | Links the object `sangc v2 build` emits |
| `taskset` | Only when `--cpu` is given |
| `target/release/sangc`, or `--sangc` | The compiler under test |

A missing `g++`, `rustc` or `taskset` stops the run before anything is timed, with
a message naming the tool; nothing is silently skipped. `tests/v2_dynamic_bench.rs`
cannot stop `cargo test`, so it names a missing compiler on stderr and skips only
the comparisons that need it (see [Tests](#tests)).

## Running

From the repository root:

```sh
cargo build --release --locked
python3 bench/v2/dynamic/run.py
```

The JSON report goes to stdout, the table goes to stderr. Selecting fewer trials,
pinning one CPU, adding the host-ISA Rust column, comparing against an older
compiler and enforcing a ratio limit:

```sh
python3 bench/v2/dynamic/run.py --trials 3
python3 bench/v2/dynamic/run.py --cpu 3 --trials 30 --json /tmp/sang-dynamic.json
python3 bench/v2/dynamic/run.py --trials 5 --rust-native
python3 bench/v2/dynamic/run.py --case call_loop --baseline /path/to/older/sangc --max-ratio 1.10
python3 bench/v2/dynamic/run.py --case effects --scale 0.25
```

| Flag | Default | Effect |
| --- | --- | --- |
| `--sangc` | `target/release/sangc` | Compiler used for the `Sang AOT` column |
| `--baseline` | none | Second `sangc` binary (older sources); adds a `Sang AOT (baseline)` column built from the same `.sg` file |
| `--trials` | 20 | Timed passes over every implementation |
| `--warmups` | 1 | Untimed passes over every implementation before the trials |
| `--scale` | 1.0 | Multiplier applied to every case's `n`; must be finite and positive |
| `--case` | all | Run only this case; repeat the flag to select several |
| `--max-ratio` | none | Enforce a limit: exit 1 when `Sang AOT`'s wall median exceeds this multiple of any other implementation's wall median |
| `--rust-native` | off | Add a second Rust column built with `-C target-cpu=native`; the plain `rustc -O` column stays |
| `--cpu` | none | Run every child under `taskset -c CPU` |
| `--json` | none | Write the JSON report to this path instead of stdout |

`--scale` multiplies `n` and truncates the product toward zero, so `--scale 0.001`
turns `n = 2000000` into `2000` and `--scale 0.25` turns `n = 1000000` into
`250000`. A scale small enough to round a case down to `n = 0` is not an error:
the case still runs and must print the zero-iteration result. `seed` is not scaled,
because it is the input whose value the loop depends on. `--scale` and
`--max-ratio` are rejected when they are NaN, infinite, zero or negative, and a
negative `n` or `seed` is rejected, so a timing run can never silently measure a
degenerate input.

No ratio limit is enforced unless `--max-ratio` is given, because a threshold
that is meaningful on one host is wrong on another; the run reports the ratios
and their verdict is `pass` unless a limit is set and breached. With a limit, a
run fails with exit status 1 and one `limits.violations` entry per breach, and
`Sang AOT` is compared against every other column, including the baseline when
`--baseline` is given and both Rust columns when `--rust-native` is given.

## Exact build and optimization flags

| Implementation | Command |
| --- | --- |
| `Sang AOT` | `sangc v2 build bench/v2/dynamic/CASE.sg -o OUT` |
| `Sang AOT (baseline)` | `BASELINE v2 build bench/v2/dynamic/CASE.sg -o OUT` |
| `C++ -O3 -march=native` | `g++ -std=c++20 -O3 -march=native -DNDEBUG bench/v2/dynamic/CASE.cpp -o OUT` |
| `Rust rustc -O` | `rustc -O bench/v2/dynamic/CASE.rs -o OUT` |
| `Rust rustc -O -C target-cpu=native` | `rustc -O -C target-cpu=native bench/v2/dynamic/CASE.rs -o OUT`, only with `--rust-native` |

`v2 build` lowers the optimized, re-verified MIR with Cranelift to an object file
and links it against the fixed runtime in `src/v2/runtime_native.c`; the linker
driver is `cc`, or `CC` when set. The MIR passes are the same ones `v2 run` uses:
constant folding, constant-branch and dead-block removal, unused pure-instruction
removal, and inlining of small non-recursive functions that touch only scalars.
Nothing in this suite disables them, and no case is handed a hint that the parent
suite's fixed operands would provide.

`rustc -O` is `-C opt-level=2`, matching the parent suite, and it targets the
default CPU of the host's target triple, not the host's own ISA: without
`-C target-cpu=native`, `rustc` emits code for the baseline x86-64 (or AArch64)
feature set. `g++` runs at `-O3` and does use `-march=native`. That asymmetry is
why the default table shows only `Rust rustc -O`: it is the plain, portable
`rustc -O` baseline the parent suite also uses, and it is kept unchanged. Pass
`--rust-native` to add a second Rust column compiled with
`-C target-cpu=native`, which is the like-for-like column against
`C++ -O3 -march=native`.

The label of every column is generated from the flags that change generated code
(`column_label` in `run.py`), so a column can never be labelled with a tuning flag
it was not built with; `-std=c++20` and `-DNDEBUG` are omitted from the label and
listed in the JSON `toolchain` record instead.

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
- **Non-negative arguments.** The oracle and the three implementations agree only
  for non-negative arguments: `arg(n)` in Sang accepts a sign, Python's `%` is
  not the C-family remainder used by `dot_product` and `effects`, and a negative
  count has no buffer meaning. The rule is therefore one rule everywhere: `run.py`
  refuses a negative `n` or `seed` before it spawns any implementation, and every
  C++ and Rust case refuses one too, with a message on stderr and exit status 1.
  A Sang program cannot express that check — `arg(n)` has no error path — so for
  the Sang column the driver's refusal is the guarantee.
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
crashes.

The oracle is deliberately written as the straightforward loop rather than as a
closed form, so it stays readable against the C++ and Rust sources. Two of the
three cases do have a closed form, used as a cross-check:

- `call_loop(n, s)` = `3 * n * (n - 1) / 2 + n * (4 * s + 6)` while nothing
  wraps, which yields `50884500` for `n = 1000` and `s = 12345`.
- `effects(n, s)` = `(s % k + n * (n + 1) / 2) % k` with `k = s % 50 + 50` for
  `n >= 1`, because reducing the state each iteration equals reducing it once at
  the end; with `n = 0` nothing is reduced, so the seed is printed unchanged.

`tests/v2_dynamic_bench.rs` pins the oracle values for six argument pairs per
case as constants, re-derives the two closed forms above, and checks all three
implementations against those constants (see [Tests](#tests)).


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
schema          "sang-bench-v2-dynamic-2"
generated_at    UTC timestamp
host            system, kernel release, machine, python, cpu count, pinned cpu
parameters      trials, warmups, scale, rust_native, max_ratio
toolchain       per compiler: resolved path, sha256 of the binary, version line,
                the exact flags and the column label. `sangc` and
                `baseline_sangc` carry the line `sangc --version` prints
                (`sangc 1.0.0`), or a null version plus a `version_note` when the
                probe prints nothing, because the sha256 is what identifies a
                build either way; the linker driver (`cc`, or `$CC`) and both
                Rust variants are here too
cases[]         case, arguments {n, seed}, expected (decimal string),
                sources {CASE.sg/CASE.cpp/CASE.rs sha256},
                implementations[label] {wall_*, cpu_*}, ratios[label]
limits          max_ratio and violations[{case, against, ratio, max_ratio}]
verdict         "pass" or "fail"
```

`expected` is a decimal string so results beyond 2^53 survive JSON round trips.
The compiler hashes and the per-case source hashes are what make a report
attributable later: two runs can be compared field by field only if they were
built by the same binaries from the same sources, and a report that omits that
cannot tell a compiler change from a host change. The `version` line of each
compiler is probed by running it with `--version` and taking its first output
line, so a candidate and a `--baseline` build are named by the version they
report as well as by their SHA-256: two sangc builds that print the same
`sangc 1.0.0` are still told apart by the hash.


## One host's historical numbers

The table below is the first run of this suite, at commit `819018d`. It predates
every optimization that landed after the suite was added: the inline checked
buffer access and constant-divisor strength reduction (`a1c4522`), the direct
effect handling and handler-frame elision (`7db39e4`, `0ebcd34`), and the affine
loop reductions (`834cfcd`, `5d44395`). It is kept as a record of that commit and
of what the suite looked like then; it is not a measurement of the current
compiler and must not be quoted as one.

20 trials, no CPU pinning, `819018d`, x86-64 Linux, `g++ 16.2.1`, `rustc 1.100.1`.
Wall median in milliseconds, then `Sang AOT` divided by that column:

| Case | Sang AOT | C++ `-O3` | Rust `-O` | Sang / C++ | Sang / Rust |
| --- | --- | --- | --- | --- | --- |
| `call_loop` (n = 2000000) | 3.85 | 1.99 | 1.97 | 1.93x | 1.95x |
| `dot_product` (n = 2000000) | 44.73 | 28.51 | 27.72 | 1.57x | 1.61x |
| `effects` (n = 1000000) | 38.80 | 4.95 | 5.65 | 7.83x | 6.86x |

These are one machine's numbers, not a claim about the compiler in general, and
at `819018d` they describe a backend that dispatched every `perform` through the
handler chain, called a runtime helper for every buffer access and left every
counted loop in place. For numbers from the current compiler, build it and rerun
this suite yourself; `--rust-native` puts the host-ISA Rust column next to the
default `rustc -O` one so a single run reports both:

```sh
cargo build --release --locked
python3 bench/v2/dynamic/run.py --rust-native --json /tmp/sang-dynamic.json
```

The table on stderr then carries `Sang AOT`, `C++ -O3 -march=native`,
`Rust rustc -O` and `Rust rustc -O -C target-cpu=native`, with one ratio per
column. The top-level [README](../../../README.md#what-changed-since-5cd09d8)
records one such run of this suite (`--trials 7`) on the same host: `call_loop`
1.25 ms against 1.46 ms for C++ and 1.40 ms for Rust, `dot_product` 31.42 ms
against 24.57 and 23.95, and `effects` 6.21 ms against 5.12 and 5.60. Treat that
as a record of one machine too: compare the ratios inside your own run, on your
own host, at `--trials 20` with `--cpu` when the host is busy.

## Caveats

- **Auto-vectorization is not equal work.** LLVM at `-O3`/`-O` can vectorize an
  accumulation loop; Cranelift does not vectorize scalar loops. The `819018d`
  notes for this section recorded one rebuild of the C++ cases with
  `-fno-tree-vectorize` that moved `call_loop` from 2.11 ms to 2.65 ms against
  `Sang AOT`'s 3.52 ms, and recorded `dot_product` as unchanged by the flag
  (28.5 ms to 27.8 ms). Those are two single processes on one host, not a paired
  experiment with repeats, and the spread the suite expects at low trial counts
  is the same order as the difference between 2.11 and 2.65 ms, so they support
  no split of the gap into "a third SIMD, the rest scalar code quality" and none
  is claimed here. Rerun the flag comparison with `--trials 20` and `--cpu` if
  such a split is needed. Note also that the affine reduction replaces a counted
  accumulation loop with its closed form when it matches, in which case there is
  no loop left to vectorize on either side; the suite does not report which
  rewrites fired for a case.
- **Bounds checks are not equal work, but they are not absent on one side.**
  Sang's `a[i]` keeps the language's mandatory index check. The C++ case reads
  `std::vector::operator[]`, which does not check by definition. The Rust case
  writes `a[i]` and `b[i]`, and `Index` on a slice does check and panics on an
  out-of-bounds index, so this column is not "Rust indexing unchecked". LLVM may
  remove that check when it can prove `i < a.len()` from the loop bound, and this
  run does not inspect the emitted code either way; what the source states is a
  checked access, so the Rust column is unchecked only if the optimizer proved it
  safe. What is specific to Sang is that the check is mandatory in the semantics
  and the current optimizer has no pass that removes it, not that the other two
  languages check nothing at all. The per-element call to a runtime helper that
  the `819018d` numbers include is gone: since `a1c4522` the condition is applied
  inline and only the failure path calls the helper.
- **Handler dispatch dominated `effects` at `819018d`.** That build kept one
  handler frame per `handle` and walked the frame chain on every `perform`, so the
  `effects` row there prices dispatch on each of its two performs, while the
  hand-written equivalents keep the state in a `mut`/`&mut` scalar and call a
  function. Dividing the row by the trip count gives about 39 ns per iteration at
  that commit; the run does not attribute that figure to dispatch, arithmetic or
  anything else, and it should not be used to price the current path. In the
  current compiler a `perform` whose innermost handler is statically visible calls
  the arm directly, and a frame that nothing can dispatch dynamically is elided.
  The `handle` in `effects.sg` sits in the same function as the `perform`s it
  serves, so this case reaches that path; the full protocol with the frame is
  still used when a `perform` can only reach its handler at run time (typically
  the handler is in a caller), when an arm aborts or escapes, or when the shape is
  not recognised, and the suite does not try to report which happened. That is
  why the row is marked historical above rather than described as a current cost.
- **Process startup is included.** In a short case, part of the wall time is
  dynamic linking and runtime setup rather than the loop. Compare with the
  `startup_floor` case in the parent directory before reading small differences.
- **The ISA differs between columns by default.** The C++ column is built with
  `-march=native`, so it uses the host's full instruction set; `rustc -O` without
  `-C target-cpu=native` targets the baseline feature set of the host's target
  triple, and Cranelift's lowering follows the CPU it was configured for. Pass
  `--rust-native` when the Rust column has to match `-march=native`. Numbers from
  different hosts are not comparable either way; compare ratios, not
  milliseconds.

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

`tests/v2_dynamic_bench.rs` builds every case with all three implementations that
are available — Sang with the native backend, the `.cpp` with the same `g++`
flags, the `.rs` with the same `rustc` flags — and runs each binary with six
argument pairs per case, seven for `effects`: `n = 0`, `n = 1`, `n = 1` with the
non-default seed `424242`, `n = 1000` with the default seed, `n = 1000` with the
non-default seed, and the benchmark's own default size. `effects` also runs
`n = 0` with the non-default seed, because that is the only case whose
zero-iteration result is the un-reduced seed rather than zero. Every run must
print the oracle value, which is pinned as a constant and re-derived from the
closed forms above where one exists. A second test runs the C++ and Rust cases
with a negative count and with a negative seed and requires a non-zero exit with
no output, which is the guard the driver applies to all three.

Only the comparison that needs a missing compiler is skipped, and the test says
so on stderr with the tool's name and a pointer to this document; the benchmark
itself refuses to start without `g++` and `rustc`. The test needs no
`python3` — the oracle values are constants — so it runs in a Rust-only CI job,
while the full suite needs the C++ and Rust toolchains described under
[Requirements](#requirements).
