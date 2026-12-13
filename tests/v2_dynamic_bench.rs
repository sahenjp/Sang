//! End-to-end coverage for the dynamic benchmark sources in
//! `bench/v2/dynamic`. Each case is built with the native object backend and run
//! with several argument pairs; the printed result must match the value the
//! independent Python oracle in `bench/v2/dynamic/run.py` produces for the same
//! arguments (the constants below). The comparison is against fixed values, not
//! against a second Sang run, so a change in the benchmark program that also
//! changes its result fails here.

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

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

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("v2")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn build_and_run(case: &str, n: &str, seed: &str) -> String {
    let dir = TempDir::new();
    let source = bench_dir().join(format!("{case}.sg"));
    let binary = dir.join(case);
    let built = cli(
        &dir.0,
        &[
            "build",
            source.to_str().unwrap(),
            "-o",
            binary.to_str().unwrap(),
        ],
    );
    assert!(
        built.status.success(),
        "{case} did not build: {}",
        String::from_utf8_lossy(&built.stderr)
    );
    let run = Command::new(&binary).args([n, seed]).output().unwrap();
    assert!(
        run.status.success(),
        "{case} failed at run time: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).unwrap().trim().to_owned()
}

/// Arguments and the result `bench/v2/dynamic/run.py`'s oracle prints for them.
const CASES: &[(&str, &[(&str, &str, &str)])] = &[
    (
        "call_loop",
        &[
            ("0", "7", "0"),
            ("1", "7", "34"),
            ("1000", "12345", "50884500"),
            ("2000000", "12345", "6098769000000"),
        ],
    ),
    (
        "dot_product",
        &[
            ("0", "7", "0"),
            ("1", "7", "49"),
            ("1000", "12345", "88321"),
            ("2000000", "12345", "175999663"),
        ],
    ),
    (
        "effects",
        &[
            ("0", "7", "7"),
            ("1", "7", "8"),
            ("1000", "12345", "35"),
            ("2000000", "12345", "20"),
        ],
    ),
];

#[test]
fn dynamic_cases_match_the_python_oracle() {
    for (case, arguments) in CASES {
        for (n, seed, expected) in *arguments {
            assert_eq!(
                build_and_run(case, n, seed),
                *expected,
                "{case} with n={n} seed={seed} disagrees with the oracle"
            );
        }
    }
}

#[test]
fn every_case_source_exists() {
    for (case, _) in CASES {
        for extension in ["sg", "cpp", "rs"] {
            let path = bench_dir().join(format!("{case}.{extension}"));
            assert!(path.is_file(), "{} is missing", path.display());
        }
    }
    assert!(bench_dir().join("run.py").is_file());
    assert!(bench_dir().join("README.md").is_file());
}
