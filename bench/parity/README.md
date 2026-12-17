# Linux native benchmark

Run from the repository root with Python 3.10+, a C++20 compiler and a
release build of sangc supporting `v2 build`.

```sh
cargo build --release
python3 bench/parity/run.py
python3 bench/parity/run.py --size 5000000 --max-ratio 1.10 --json target/parity/gate.json
```

To check only the C++ baseline, run
`python3 bench/parity/run.py --cpp-only --trials 3`. This mode cannot
establish parity and rejects a ratio gate. Override the executables with
`--cxx clang++` or `--sangc PATH`. C++ uses `-std=c++20 -O3 -march=native -DNDEBUG`.
Sang uses the optimization and CPU target defaults of `sangc v2 build`.
Check those defaults when interpreting a comparison. Use the same idle
machine, CPU affinity, toolchains and power settings across runs.

To compare two versions of Sang against the same C++ build, save a copy
of the older compiler before rebuilding. Pass its path to `--baseline`.

```sh
python3 bench/parity/run.py --baseline target/sangc-before --trials 24 --size 5000000
```

The three-way run cycles through all six execution orders. Use a multiple of
six trials for equal representation. Both Sang builds must match the same
oracle. The report includes both compiler hashes and `sang_over_baseline`,
the new median divided by the old one. The `--max-ratio` gate still uses C++.

Each program takes a runtime length (default 2,000,000) and prints one integer.
Use only lengths from 0 through 10,000,000, including for direct invocations.
The driver enforces that range. At the upper limit the two dot buffers use
160 MB. The dot sum is at most 352 times the length. Both recurrences
multiply a state below 2^31 by 48,271. Even putting every histogram update
in the highest weighted bin gives at most 65,536 times the squared length,
below the signed 64-bit limit.

* Dot initializes two buffers with residues modulo 17 and 23 and reduces
  their products. Python uses the 391-element period.
* Recurrence feeds each modular result into the next multiply and add.
  Python checks the sequence with arbitrary-precision integers.
* Histogram uses a Park-Miller sequence to index 65,536 bins. The result
  weights squared counts by one-based bin position. Python adds each
  change in the squared count during insertion.
* Prefix writes the low eight bits of each index to a dynamically sized
  buffer and totals its inclusive prefix sums. Python counts each input's
  contribution directly. The result is at most `255 * n * (n + 1) / 2`.

The driver builds once per case and language, checks zero, small lengths,
period and bin-count boundaries plus the requested length, then alternates
which executable runs first each round. Every invocation, including the
two warmups and 20 measured trials per language, must match the oracle.
Change these counts with `--warmup` and `--trials`. A failed build, process
or check exits immediately. A gate fails after writing the report if **any**
Sang median divided by its C++ median exceeds the threshold.

The default report `target/parity/results.json` is replaced on success or
gate failure. It contains the build commands, source and compiler metadata,
outputs, run order, wall and CPU times in nanoseconds, median, nearest-rank wall p95 and
Linux wait4 peak RSS in KiB. Process timings include startup, allocation,
initialization, output and exit. CPU time sums the user and system time from
`wait4`. It helps distinguish scheduler delays from time spent executing.
Ratios use wall time. Builds exclude building the compiler itself.
RSS can include memory inherited from the Python launcher before exec,
especially for small workloads. Build RSS reflects the largest individual
process reported by wait4, not the sum of concurrent processes.
