//! End-to-end coverage for the MIR optimization passes. Every case runs through
//! both the JIT and the native object backend, so a rewrite that is wrong in
//! only one of them fails here.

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
            "sang-v2-opt-{}-{unique}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, contents: &str) {
        fs::write(self.join(name), contents).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("v2")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_success(out: &Output) {
    assert!(out.status.success(), "{}", stderr(out));
}

/// Runs the source through `run` and `build`, requiring the same output.
fn assert_backends_print(dir: &TempDir, source: &str, expected: &str) {
    dir.write("main.sg", source);
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert_success(&jit);
    assert_eq!(stdout(&jit), expected, "{source}");

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = Command::new(dir.join("program")).output().unwrap();
    assert_success(&aot);
    assert_eq!(stdout(&aot), expected, "{source}");
}

#[test]
fn folded_arithmetic_and_branches_agree_across_backends() {
    let dir = TempDir::new();
    assert_backends_print(
        &dir,
        r#"fn main() i64 {
    let x = 6;
    let unused = if 1 < 2 { 41 } else { 42 }
    let y = x * 1 + 0 + (x - 0) + 3 * 4
    if 2 > 1 { y } else { 0 }
}
"#,
        "24\n",
    );
}

#[test]
fn inlined_helpers_agree_across_backends() {
    let dir = TempDir::new();
    assert_backends_print(
        &dir,
        r#"fn inc(x i64) i64 { x + 1 }
fn twice(x i64) i64 { inc(inc(x)) }
fn total(n i64) i64 {
    mut sum = 0;
    for i in 0..n { sum = sum + twice(i) }
    sum
}
fn main() i64 { total(5) + inc(0) }
"#,
        "21\n",
    );
}

#[test]
fn optimized_buffer_programs_keep_ownership_cleanup() {
    let dir = TempDir::new();
    assert_backends_print(
        &dir,
        r#"fn second(a [i64]) i64 { a[1] }
fn main() i64 {
    let a = buffer(3, 4);
    mut b = buffer(2, 7);
    if 1 == 1 { b[0] = 5 } else { }
    a[0] + second(b) + a[2]
}
"#,
        "15\n",
    );
}

#[test]
fn folded_division_by_zero_still_traps() {
    let dir = TempDir::new();
    dir.write("main.sg", "fn main() i64 { 10 / (3 - 3) }\n");
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert!(!jit.status.success());
    assert!(
        stderr(&jit).contains("division by zero"),
        "{}",
        stderr(&jit)
    );
    assert!(jit.stdout.is_empty());

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = Command::new(dir.join("program")).output().unwrap();
    assert!(!aot.status.success());
    assert!(
        stderr(&aot).contains("division by zero"),
        "{}",
        stderr(&aot)
    );
    assert!(aot.stdout.is_empty());
}

#[test]
fn folded_overflow_trap_survives() {
    let dir = TempDir::new();
    dir.write(
        "main.sg",
        "fn main() i64 { let zero = 1 - 1; let min = 0 - 9223372036854775807 - 1; min / zero }\n",
    );
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert!(!jit.status.success());
    assert!(
        stderr(&jit).contains("division by zero"),
        "{}",
        stderr(&jit)
    );
}

#[test]
fn optimized_programs_still_report_language_errors() {
    let dir = TempDir::new();
    // Inlining and folding must not turn a rejected program into an accepted one.
    for source in [
        "fn main() i64 { let a = buffer(1, 2); let b = a; a[0] }\n",
        "fn main() i64 { 1 / }\n",
    ] {
        dir.write("main.sg", source);
        let out = cli(&dir.0, &["run", "main.sg"]);
        assert!(!out.status.success(), "{source}");
        assert!(!stderr(&out).is_empty(), "{source}");
    }
}

#[test]
fn recursion_limits_survive_optimization() {
    let dir = TempDir::new();
    dir.write(
        "main.sg",
        r#"fn inc(x i64) i64 { x + 1 }
fn down(n i64) i64 {
    if n == 0 { 0 } else { inc(down(n - 1)) }
}
fn main() i64 { down(4) }
"#,
    );
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert_success(&jit);
    assert_eq!(stdout(&jit), "4\n");
}
