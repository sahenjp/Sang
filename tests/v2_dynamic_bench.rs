//! End-to-end coverage for the dynamic benchmark sources in
//! `bench/v2/dynamic`.
//!
//! Each case is built for every implementation `bench/v2/dynamic/run.py`
//! measures — Sang with the native object backend, the C++ file with `g++` and
//! the Rust file with `rustc` — and then run with the same `(n, seed)` argument
//! pairs. Every implementation must print the value an independent oracle
//! produces for those arguments: the constants below, which come from the Python
//! oracle in `run.py`, and which the two closed forms in this file re-derive for
//! the cases that have one. The comparison is against a fixed value rather than
//! against another Sang run, so a change that keeps the three implementations
//! consistent with each other but wrong still fails here.
//!
//! The arguments cover the zero-iteration case, one iteration, a seed other than
//! the benchmark's default, the ordinary scale used for quick runs and the
//! benchmark's own default size. Each binary is built once and reused for every
//! argument pair.
//!
//! `g++` and `rustc` are part of this suite's contract, so a missing one is
//! reported by name instead of passing silently; only the comparisons that need
//! it are skipped, and `bench/v2/dynamic/README.md` lists the full toolchain.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// The C++ flags `run.py` builds the C++ column with.
const CPP_FLAGS: &[&str] = &["-std=c++20", "-O3", "-march=native", "-DNDEBUG"];

/// The Rust flags `run.py` builds its default `rustc -O` column with.
const RUST_FLAGS: &[&str] = &["-O"];

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sang-v2-dynamic-bench-{}-{unique}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bench_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/v2/dynamic")
}

/// Path of one case source, asserted to exist so a missing file names itself
/// instead of surfacing as a compiler diagnostic about an empty argument.
fn source(case: &str, extension: &str) -> PathBuf {
    let path = bench_dir().join(format!("{case}.{extension}"));
    assert!(path.is_file(), "{} is missing", path.display());
    path
}

/// Runs a build command in `temp`, with diagnostics on failure.
fn compile(command: &mut Command, description: &str) {
    let built = command.output().unwrap();
    assert!(
        built.status.success(),
        "{description} did not build: {}",
        String::from_utf8_lossy(&built.stderr)
    );
}

/// Runs one binary with the case arguments and returns its raw output.
fn run(binary: &Path, n: &str, seed: &str) -> Output {
    Command::new(binary)
        .args([n, seed])
        .output()
        .unwrap_or_else(|error| panic!("{} could not run: {error}", binary.display()))
}

/// Whether a compiler is on `PATH`; a missing one is reported, never assumed.
fn have_tool(tool: &str, purpose: &str) -> bool {
    let found = Command::new(tool)
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false);
    if !found {
        eprintln!(
            "skipping {purpose}: `{tool}` is not on PATH. The benchmark requires it; \
             see bench/v2/dynamic/README.md."
        );
    }
    found
}

struct Binaries {
    sang: PathBuf,
    cpp: Option<PathBuf>,
    rust: Option<PathBuf>,
}

/// Builds one case once per implementation that is available on this host.
fn build_case(case: &str, temp: &TempDir, cpp: bool, rust: bool) -> Binaries {
    let sang = temp.join(&format!("{case}.sang.out"));
    compile(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build"])
            .arg(source(case, "sg"))
            .arg("-o")
            .arg(&sang)
            .current_dir(&temp.0),
        &format!("{case}.sg"),
    );

    let cpp_binary = cpp.then(|| {
        let binary = temp.join(&format!("{case}.cpp.out"));
        compile(
            Command::new("g++")
                .args(CPP_FLAGS)
                .arg(source(case, "cpp"))
                .arg("-o")
                .arg(&binary)
                .current_dir(&temp.0),
            &format!("{case}.cpp"),
        );
        binary
    });

    let rust_binary = rust.then(|| {
        let binary = temp.join(&format!("{case}.rs.out"));
        compile(
            Command::new("rustc")
                .args(RUST_FLAGS)
                .arg(source(case, "rs"))
                .arg("-o")
                .arg(&binary)
                .current_dir(&temp.0),
            &format!("{case}.rs"),
        );
        binary
    });

    Binaries {
        sang,
        cpp: cpp_binary,
        rust: rust_binary,
    }
}

/// One `(n, seed)` pair and the result the Python oracle prints for it.
struct Argument {
    n: &'static str,
    seed: &'static str,
    expected: i64,
}

const fn argument(n: &'static str, seed: &'static str, expected: i64) -> Argument {
    Argument { n, seed, expected }
}

/// Arguments and the oracle's result, per case. The seeds are all distinct from
/// nothing: `12345` is the benchmark's default, `7` keeps the small cases
/// readable and `424242` is a seed no default and no run.py example uses.
const CASES: &[(&str, &[Argument])] = &[
    (
        "call_loop",
        &[
            argument("0", "7", 0),
            argument("1", "7", 34),
            argument("1", "424242", 1_696_974),
            argument("1000", "12345", 50_884_500),
            argument("1000", "424242", 1_698_472_500),
            argument("2000000", "12345", 6_098_769_000_000),
        ],
    ),
    (
        "dot_product",
        &[
            argument("0", "7", 0),
            argument("1", "7", 49),
            argument("1", "424242", 49),
            argument("1000", "12345", 88_321),
            argument("1000", "424242", 88_312),
            argument("2000000", "12345", 175_999_663),
        ],
    ),
    (
        "effects",
        &[
            argument("0", "7", 7),
            argument("0", "424242", 424_242),
            argument("1", "7", 8),
            argument("1", "424242", 31),
            argument("1000", "12345", 35),
            argument("1000", "424242", 50),
            argument("1000000", "12345", 80),
        ],
    ),
];

/// `call_loop` adds `3 * (i + seed + 2) + seed` per iteration, which sums to
/// `3 * n * (n - 1) / 2 + n * (4 * seed + 6)` while nothing wraps.
fn call_loop_closed_form(n: i64, seed: i64) -> i128 {
    let n = i128::from(n);
    let seed = i128::from(seed);
    3 * n * (n - 1) / 2 + n * (4 * seed + 6)
}

/// `effects` reduces `total = (total + i + 1) % k` every iteration, so after `n`
/// iterations with `n >= 1` the state is `(seed + n * (n + 1) / 2) % k` with
/// `k = seed % 50 + 50`: reducing at the end gives the same value as reducing
/// every step. With `n = 0` nothing is reduced, so the seed itself is printed.
fn effects_closed_form(n: i64, seed: i64) -> i128 {
    if n == 0 {
        return i128::from(seed);
    }
    let k = i128::from(seed % 50 + 50);
    let n = i128::from(n);
    let seed = i128::from(seed);
    (seed % k + n * (n + 1) / 2) % k
}

#[test]
fn dynamic_cases_match_the_independent_oracle() {
    let have_cpp = have_tool("g++", "the C++ comparison of every dynamic case");
    let have_rust = have_tool("rustc", "the Rust comparison of every dynamic case");
    let temp = TempDir::new();

    for (case, arguments) in CASES {
        let binaries = build_case(case, &temp, have_cpp, have_rust);
        let implementations = [
            ("Sang AOT", Some(&binaries.sang)),
            ("C++", binaries.cpp.as_ref()),
            ("Rust", binaries.rust.as_ref()),
        ];
        for argument in *arguments {
            let n: i64 = argument.n.parse().unwrap();
            let seed: i64 = argument.seed.parse().unwrap();
            assert!(
                n >= 0,
                "{case}: the argument table may not pass a negative count"
            );
            assert!(
                seed >= 0,
                "{case}: the argument table may not pass a negative seed"
            );

            // An independent derivation of the oracle constant, for the cases
            // that have a closed form.
            let derived = match *case {
                "call_loop" => Some(call_loop_closed_form(n, seed)),
                "effects" => Some(effects_closed_form(n, seed)),
                _ => None,
            };
            if let Some(derived) = derived {
                assert_eq!(
                    derived,
                    i128::from(argument.expected),
                    "{case}: the oracle constant for n={n} seed={seed} disagrees with \
                     its closed form"
                );
            }

            let wanted = format!("{}\n", argument.expected);
            for (label, binary) in implementations {
                let Some(binary) = binary else {
                    continue;
                };
                let completed = run(binary, argument.n, argument.seed);
                assert!(
                    completed.status.success(),
                    "{case} ({label}) failed at run time with n={n} seed={seed}: {}",
                    String::from_utf8_lossy(&completed.stderr)
                );
                assert_eq!(
                    String::from_utf8(completed.stdout).expect("non-UTF-8 output"),
                    wanted,
                    "{case} ({label}) disagrees with the oracle at n={n} seed={seed}"
                );
            }
        }
    }
}

#[test]
fn negative_arguments_are_rejected_by_the_hand_written_cases() {
    let have_cpp = have_tool("g++", "the argument guards of the C++ cases");
    let have_rust = have_tool("rustc", "the argument guards of the Rust cases");
    if !have_cpp && !have_rust {
        return;
    }
    let temp = TempDir::new();

    // The suite's driver refuses a negative count or seed before it spawns
    // anything, because Sang's `arg(n)` accepts a sign while the C-family `%`
    // behind `dot_product` and `effects` does not mean what Python's does. The
    // hand-written cases carry the same rule, so a stray negative fails loudly
    // instead of printing a plausible number.
    for (case, _) in CASES {
        let binaries = build_case(case, &temp, have_cpp, have_rust);
        for (label, binary) in [("C++", binaries.cpp), ("Rust", binaries.rust)] {
            let Some(binary) = binary else {
                continue;
            };
            for (n, seed) in [("-1", "12345"), ("1000", "-1")] {
                let completed = run(&binary, n, seed);
                assert!(
                    !completed.status.success(),
                    "{case} ({label}) accepted n={n} seed={seed} instead of rejecting it"
                );
                assert!(
                    completed.stdout.is_empty(),
                    "{case} ({label}) printed {:?} for n={n} seed={seed}",
                    String::from_utf8_lossy(&completed.stdout)
                );
            }
        }
    }
}
