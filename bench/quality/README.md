# Sang quality checks

From the repository root on Linux 5.3+ with Python 3.9+ (pidfd support),
Cargo, rustc, cc and g++ with LTO support:

```sh
cargo build --release --locked && python3 bench/quality/run.py --trials 5
```

The default report is `bench/quality/results.json` (ignored, overwritten).
Use `--output PATH` to retain a run. Each row contains the command, trial
(zero-based), wall milliseconds, peak RSS in KiB, exit status, timeout flag,
and the first 4096 bytes of each output stream when available. Version rows
identify the compilers. CC and CXX each accept one executable. Keep the
checkout revision, CPU, compiler versions and system load fixed for comparisons.

## What the numbers cover

* Each round builds all three programs to fresh paths, then runs each successful
  build once. Both phases rotate the starting language. There is no discarded
  warmup. Use a multiple of three for balanced positions and at least 30 rounds
  for a less noisy estimate. The summary uses successful samples only, with
  median and nearest-rank p95 (the maximum for five trials). Any failure
  makes the command exit nonzero. Check failures before comparing summaries.
* Build time includes compiler startup through linking, excluding the initial
  Cargo build of sangc. C++ mirrors the C backend's optimization flags. Rust
  uses optimized native code with fat LTO, which can also optimize the Rust
  standard library and increase build cost. These are specific configurations.
* Native time covers process launch through exit, including allocation, filling,
  reduction, printing and teardown. Linux wait4 reports the largest individual
  peak RSS including waited-for children, without summing concurrent processes.
  File caches, scheduling and CPU frequency are uncontrolled.
* The existing dot_product sources in examples/ and bench/ each allocate two
  zero-initialized i64 vectors of length 10,000,000, fill them with i % 17 and
  i % 23, and sum pairwise products. The independent oracle sums complete
  391-element periods algebraically plus the remainder. There is no recursion.
  Allocation strategies, zero-fill elision, bounds checks and vectorization
  can differ. This single fixed-size workload cannot establish overall speed.

## Stability and optional v2

A valid check must pass before malformed checks can earn credit. Six fixed
cases cover truncation, illegal tokens, unmatched delimiters, undefined names,
unterminated strings and unexpected Unicode. Each must exit 1 with a diagnostic
within 3 seconds. Signals, common panic markers, usage errors and unexpected
success fail the run. Builds have 60 seconds and other commands 10 seconds.
These probes cover selected failures only and do not verify diagnostic accuracy.

Add `--v2` to also check `fn main() i64 { 42 }`, require `sangc v2 run FILE`
to print 42 and exit zero, and probe malformed brace syntax. Missing v2 support
fails its positive control. The separate `jit_cold` series measures a fresh CLI
process per trial including frontend, compilation and execution of this tiny
program. It assumes the v2 backend uses JIT and cannot isolate JIT time or
measure steady-state throughput. Keep it separate from native dot product results.
