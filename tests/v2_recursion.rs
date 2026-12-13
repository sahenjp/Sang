use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);

impl Source {
    fn new(source: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "sang-v2-recursion-test-{}-{}.sg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }

    fn run(&self) -> Output {
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg("ulimit -c 0; exec \"$@\"")
            .arg("sangc-recursion-test")
            .arg(env!("CARGO_BIN_EXE_sangc"))
            .arg("v2")
            .arg("run")
            .arg(&self.0);
        command.output().unwrap()
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run_source(source: &str) -> Output {
    Source::new(source).run()
}

fn assert_depth_error(out: Output) {
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("sang runtime error: maximum call depth exceeded"),
        "{stderr}"
    );
    assert!(!stderr.contains("overflowed its stack"), "{stderr}");
    assert!(!stderr.contains("fatal runtime error"), "{stderr}");
    assert!(!stderr.contains("core dumped"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn infinite_self_recursion_is_a_runtime_diagnostic() {
    let out = run_source("fn f() i64 { f() }\nfn main() i64 { f() }\n");
    assert_depth_error(out);
}

#[test]
fn infinite_mutual_recursion_is_a_runtime_diagnostic() {
    let out = run_source("fn a() i64 { b() }\nfn b() i64 { a() }\nfn main() i64 { a() }\n");
    assert_depth_error(out);
}

#[test]
fn finite_recursion_still_runs() {
    let out = run_source(
        "fn down(n i64) i64 {\n  if n == 0 { 0 } else { down(n - 1) }\n}\nfn main() i64 { down(512) }\n",
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"0\n");
}

#[test]
fn fibonacci_recursion_still_runs() {
    let out = run_source(
        "fn fib(n i64) i64 {\n  if n < 2 { n } else { fib(n - 1) + fib(n - 2) }\n}\nfn main() i64 { fib(18) }\n",
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"2584\n");
}

#[test]
fn high_arity_finite_recursion_passes_user_arguments_and_fuel() {
    let out = run_source(
        "fn count(n, a, b, c, d, e, f, g i64) i64 {\n  if n == 0 { a + b + c + d + e + f + g } else { count(n - 1, a, b, c, d, e, f, g) }\n}\nfn main() i64 { count(4, 1, 2, 3, 4, 5, 6, 7) }\n",
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"28\n");
}

#[test]
fn many_sequential_calls_do_not_consume_recursion_budget() {
    let terms = 128;
    let expr = vec!["one()"; terms].join(" + ");
    let source = format!("fn one() i64 {{ 1 }}\nfn main() i64 {{ {expr} }}\n");
    let out = run_source(&source);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, format!("{terms}\n").as_bytes());
}
