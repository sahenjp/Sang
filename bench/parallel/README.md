# Parallel reductions on Linux

Build the compiler with `cargo build --release --locked`. Run the following
from the repository root with Python 3.10+, g++ and rustc on PATH.

```sh
python3 -B bench/parallel/run.py --workload mix --json target/parallel/mix.json
python3 -B bench/parallel/run.py --workload scramble --json target/parallel/scramble.json
```

The default workload has two million independent inputs. Use `--size N`
for 0 through 10,000,000 and `--workers 1 2 4 8` to choose worker counts.
The driver always includes one worker. Each implementation uses the calling
thread for the first partition. Use the same CPU affinity for every build,
for example by prefixing the driver with `taskset -c 0-7` on a suitable host.

- `mix` runs eight modular multiply-add steps. The Python oracle composes
  the coefficients using arbitrary-precision arithmetic. The C++ and Rust
  columns with a `_composed` suffix implement the equivalent formula
  explicitly. Compare those with the ordinary loop versions to separate
  algorithmic simplification from threading.
- `scramble` runs eight rounds of multiplication, addition, XOR, division and
  masking. Python evaluates every round. The same C++ and Rust source files
  select this implementation with compile flags.
- `sang` uses default x86-64 code generation. `sang_native`, C++ and Rust
  target the build CPU. An optional `--baseline PATH` adds an older Sang
  compiler supporting the selected program.

Every check, warmup and timed execution must match the oracle. Wall time
includes startup, thread creation, joining, printing and exit. The JSON includes
compiler flags, hashes, raw samples, median wall and CPU time, nearest-rank
p95 and speedup relative to each implementation's own single-worker median.
Extra workers can cost more than they save on short computations.
