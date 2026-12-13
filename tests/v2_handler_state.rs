//! Stateful effect handlers across the optimizer's fast paths.
//!
//! The optimizer inlines small effectful helpers, resolves their `perform`
//! sites to the handler arms, and then drops handler frames that no dynamic
//! dispatch can reach, keeping captures in plain locals. These tests hold that
//! fast path to the same behaviour as the general path: every value is
//! checked against an independently computed oracle at run-time sizes, and
//! every fallback shape — aborting arms, helpers too large to inline,
//! recursion, shadowing — keeps its result.
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

/// One compiled case: the source on disk plus its built native binary.
struct Case {
    dir: Scratch,
    compiler: std::path::PathBuf,
}

impl Case {
    fn new(source: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = Scratch(std::env::temp_dir().join(format!(
            "sang-handler-state-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        )));
        fs::create_dir(&dir.0).unwrap();
        fs::write(dir.0.join("main.sg"), source).unwrap();
        let compiler = std::path::PathBuf::from(env!("CARGO_BIN_EXE_sangc"));
        let build = Command::new(&compiler)
            .current_dir(&dir.0)
            .args(["v2", "build", "main.sg", "-o", "program"])
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        Self { dir, compiler }
    }

    /// The JIT and the native binary must agree, on the given arguments.
    fn both(&self, args: &[&str], expected: &str) {
        let mut run = Command::new(&self.compiler);
        run.current_dir(&self.dir.0)
            .args(["v2", "run", "main.sg", "--"])
            .args(args);
        assert_eq!(
            success(run.output().unwrap()),
            expected,
            "JIT with {args:?}"
        );
        let native = Command::new(self.dir.0.join("program"))
            .current_dir(&self.dir.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(success(native), expected, "AOT with {args:?}");
    }

    /// Both backends must trap with the same runtime error.
    fn both_trap(&self, args: &[&str], message: &str) {
        let mut run = Command::new(&self.compiler);
        run.current_dir(&self.dir.0)
            .args(["v2", "run", "main.sg", "--"])
            .args(args);
        let jit = run.output().unwrap();
        assert_trap(&jit, message, "JIT");
        let native = Command::new(self.dir.0.join("program"))
            .current_dir(&self.dir.0)
            .args(args)
            .output()
            .unwrap();
        assert_trap(&native, message, "AOT");
    }
}

fn assert_trap(output: &Output, message: &str, backend: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{backend}: {stderr}");
    assert!(stdout_is_empty(output), "{backend} wrote to stdout");
    assert!(stderr.contains(message), "{backend} stderr: {stderr}");
}

fn stdout_is_empty(output: &Output) -> bool {
    output.stdout.is_empty()
}

/// The bench shape: a helper performs two operations of a stateful handler
/// under checked arithmetic, inside a loop with run-time bounds.
const STATEFUL_LOOP: &str = r#"
    effect State {
        op get() i64
        op set(value i64) i64
    }

    fn step(n, k i64) i64 !State {
        let current = perform State::get();
        perform State::set((current + n) % k)
    }

    fn main() i64 {
        let n = arg(0);
        let seed = arg(1);
        let k = seed % 50 + 50;
        mut total = seed;
        mut i = 0;
        while i < n {
            handle {
                step(i + 1, k)
                perform State::get()
            } with {
                State::get() => resume(total),
                State::set(value) => { total = value; resume(0) }
            }
            i = i + 1
        }
        total
    }
"#;

/// The value `STATEFUL_LOOP` prints for `(n, seed)`, computed the way the
/// independent benchmark oracle does: wrapping i64 arithmetic, remainder by
/// the seed-derived modulus.
fn stateful_loop_oracle(n: i64, seed: i64) -> i64 {
    let k = seed % 50 + 50;
    let mut total = seed;
    for i in 0..n {
        total = total.wrapping_add(i + 1) % k;
    }
    total
}

#[test]
fn stateful_two_operation_handler_loop_matches_the_oracle() {
    let case = Case::new(STATEFUL_LOOP);
    for (n, seed) in [
        (0, 7),
        (1, 7),
        (2, 0),
        (5, 12345),
        (100, 999),
        (1000, 12345),
        (100_000, 12345),
    ] {
        let expected = format!("{}\n", stateful_loop_oracle(n, seed));
        case.both(&[&n.to_string(), &seed.to_string()], &expected);
    }
}

#[test]
fn checked_remainder_trap_survives_the_fast_path() {
    // Same shape, but the modulus is `seed % 50`, so a seed that is a multiple
    // of fifty makes the helper's remainder trap at run time. The fast path
    // must trap identically, not silently skip the guard.
    let source = r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn step(n, k i64) i64 !State {
            let current = perform State::get();
            perform State::set((current + n) % k)
        }

        fn main() i64 {
            let n = arg(0);
            let k = arg(1) % 50;
            mut total = arg(1);
            mut i = 0;
            while i < n {
                handle {
                    step(i + 1, k)
                    perform State::get()
                } with {
                    State::get() => resume(total),
                    State::set(value) => { total = value; resume(0) }
                }
                i = i + 1
            }
            total
        }
    "#;
    let case = Case::new(source);
    // A non-trapping seed still produces the oracle value.
    let oracle = |n: i64, seed: i64| {
        let k = seed % 50;
        let mut total = seed;
        for i in 0..n {
            total = total.wrapping_add(i + 1) % k;
        }
        total
    };
    let expected = format!("{}\n", oracle(500, 7));
    case.both(&["500", "7"], &expected);
    // A zero modulus traps on the first remainder.
    case.both_trap(&["10", "50"], "division by zero");
    case.both_trap(&["1", "100"], "division by zero");
}

#[test]
fn aborting_state_arm_still_unwinds() {
    // The set arm updates the captured state and then aborts with its
    // argument, so the handler frame must stay on the dynamic path for the
    // abort to unwind to.
    let source = r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn main() i64 {
            mut total = 0;
            let r = handle {
                perform State::set(arg(0));
                perform State::get()
            } with {
                State::get() => resume(total),
                State::set(value) => { total = value; value }
            };
            r * 10 + total
        }
    "#;
    let case = Case::new(source);
    case.both(&["5"], "55\n");
    case.both(&["-3"], "-33\n");
    case.both(&["123", "ignored"], "1353\n");
}

#[test]
fn large_stateful_helper_keeps_the_dynamic_path() {
    // The helper is far over the inlining limit, so its perform stays
    // dynamic and the handler frame stays linked while it runs.
    let mut source = String::from(
        "effect State {\n    op get() i64\n    op set(value i64) i64\n}\n\
         fn big(n i64) i64 !State {\n    mut a = n;\n",
    );
    for _ in 0..30 {
        source.push_str("    a = a + 1;\n");
    }
    source.push_str(
        "    perform State::get() + a\n}\n\
         fn main() i64 {\n    mut total = arg(0);\n    \
         handle { big(1) } with {\n        \
         State::get() => resume(total),\n        \
         State::set(value) => { total = value; resume(0) }\n    }\n}\n",
    );
    let case = Case::new(&source);
    // `big` returns the resumed state plus its own count.
    case.both(&["9"], "40\n");
    case.both(&["-4"], "27\n");
}

#[test]
fn reentrant_stateful_recursion_stays_correct() {
    let source = r#"
        effect Acc {
            op add(n i64) i64
        }

        fn walk(n i64) i64 {
            mut total = 0;
            handle {
                if n == 0 { perform Acc::add(arg(0)) } else { walk(n - 1); perform Acc::add(1) }
            } with {
                Acc::add(k) => { total = total + k; resume(total) }
            }
        }

        fn main() i64 {
            walk(arg(1))
        }
    "#;
    let case = Case::new(source);
    case.both(&["42", "0"], "42\n");
    case.both(&["42", "1"], "1\n");
    case.both(&["7", "5"], "1\n");
    case.both(&["7", "20"], "1\n");
}

#[test]
fn nested_stateful_handles_stay_separate() {
    // Two handles of the same effect capture different mutable bindings;
    // captures snapshot at entry and write back at exit.
    let source = r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn main() i64 {
            mut a = arg(0);
            mut b = 100;
            let r = handle {
                perform State::set(a + 1);
                let inner = handle {
                    perform State::set(b + 1)
                } with {
                    State::get() => resume(a),
                    State::set(value) => { a = value; resume(0) }
                };
                inner
            } with {
                State::get() => resume(b),
                State::set(value) => { b = value; resume(0) }
            };
            r * 1000 + a * 10 + b
        }
    "#;
    let case = Case::new(source);
    case.both(&["5"], "1016\n");
    case.both(&["41"], "1052\n");
}

#[test]
fn handle_body_side_effects_survive_frame_elision() {
    // The body writes a byte per iteration under the elided frame; a program
    // that can write bytes prints them instead of its result.
    let source = r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn step(n, k i64) i64 !State {
            let current = perform State::get();
            perform State::set((current + n) % k)
        }

        fn main() i64 {
            let n = arg(0);
            let k = arg(1) % 50 + 50;
            mut total = arg(1);
            mut i = 0;
            while i < n {
                handle {
                    step(i + 1, k);
                    write_byte(48);
                    perform State::get()
                } with {
                    State::get() => resume(total),
                    State::set(value) => { total = value; resume(0) }
                }
                i = i + 1
            }
            total
        }
    "#;
    let case = Case::new(source);
    case.both(&["0", "7"], "");
    case.both(&["1", "7"], "0");
    case.both(&["10", "7"], "0000000000");
}

#[test]
fn extern_call_under_an_elided_frame_keeps_its_result() {
    // An extern function cannot perform a Sang effect, so the frame is still
    // elided while it runs; its result must flow back untouched.
    let source = r#"
        extern "C" fn labs(x i64) i64

        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn main() i64 {
            mut total = 0;
            let r = handle {
                perform State::set(labs(arg(0)));
                perform State::get()
            } with {
                State::get() => resume(total),
                State::set(value) => { total = value; resume(0) }
            };
            r + total
        }
    "#;
    let case = Case::new(source);
    case.both(&["-42"], "84\n");
    case.both(&["7"], "14\n");
}
