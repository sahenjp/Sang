use sangc::v2::{cli::analyze, format};
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn failure(output: Output) -> String {
    assert!(
        !output.status.success(),
        "expected a compile error, got: {}",
        String::from_utf8(output.stdout).unwrap()
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Compile and execute the same source through the JIT and through the native
/// object backend, with the given runtime arguments; both must agree.
fn both(source: &str, args: &[&str], expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-effect-opt-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    let cli = |arguments: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir)
            .arg("v2")
            .args(arguments)
            .output()
            .unwrap()
    };
    let mut run = vec!["run", "main.sg", "--"];
    run.extend(args.iter().copied());
    assert_eq!(success(cli(&run)), expected);
    success(cli(&["build", "main.sg", "-o", "program"]));
    let binary = Command::new(dir.join("program"))
        .args(args)
        .output()
        .unwrap();
    assert_eq!(success(binary), expected);
    fs::remove_dir_all(&dir).unwrap();
}

fn compile_error(source: &str) -> String {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-effect-opt-error-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .current_dir(&dir)
        .args(["v2", "run", "main.sg"])
        .output()
        .unwrap();
    let stderr = failure(output);
    fs::remove_dir_all(&dir).unwrap();
    stderr
}

/// The counter benchmark shape, with the iteration count as a runtime input so
/// one source covers several loop depths.
fn counted_counter() -> &'static str {
    r#"
    effect Counter {
        op bump(n i64) i64
    }

    fn add_one() i64 !Counter {
        perform Counter::bump(1)
    }

    fn main() i64 {
        mut total = 0;
        mut i = 0;
        while i < arg(0) {
            handle {
                add_one()
            } with {
                Counter::bump(n) => {
                    total = total + n;
                    resume(total)
                }
            };
            i = i + 1
        }
        total
    }
"#
}

#[test]
fn a_helper_performing_under_a_handler_runs_the_same_at_every_count() {
    let source = counted_counter();
    for count in ["0", "1", "2", "17", "1000"] {
        let expected = format!("{count}\n");
        both(source, &[count], &expected);
    }
}

#[test]
fn stateful_captures_survive_the_optimized_perform_path() {
    // The arm writes captured state into the handler frame, which the handle
    // copies back when it leaves; the body itself still reads the original
    // local, so `set` only becomes visible through a following `get`.
    both(
        r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }

        fn get() i64 !State {
            perform State::get()
        }

        fn put(value i64) i64 !State {
            perform State::set(value)
        }

        fn main() i64 {
            mut total = arg(0);
            let inside = handle {
                put(total + 2);
                put(get() + 3);
                get()
            } with {
                State::get() => resume(total),
                State::set(value) => { total = value; resume(0) }
            };
            inside * 100 + total
        }
    "#,
        &["40"],
        "4545\n",
    );
}

#[test]
fn nested_and_shadowing_handlers_keep_their_frames_separate() {
    both(
        r#"
        effect Ask {
            op ask(n i64) i64
        }

        fn main() i64 {
            let outer = handle {
                let inner = handle {
                    perform Ask::ask(3)
                } with { Ask::ask(n) => resume(n + 100) };
                inner + perform Ask::ask(4)
            } with { Ask::ask(n) => resume(n * 1000) };
            outer
        }
    "#,
        &[],
        "4103\n",
    );
}

#[test]
fn an_aborting_arm_still_replaces_the_rest_of_the_block() {
    both(
        r#"
        effect Fail {
            op fail(code i64) i64
        }

        fn risky(n i64) i64 !Fail {
            if n > arg(0) { perform Fail::fail(n) } else { n }
        }

        fn main() i64 {
            let first = handle { risky(1) + 1000 } with { Fail::fail(code) => code * 10 };
            let second = handle { risky(50) + 1000 } with { Fail::fail(code) => code * 10 };
            first * 10000 + second
        }
    "#,
        &["10"],
        "10010500\n",
    );
}

#[test]
fn an_arm_can_still_abort_to_a_handler_further_out() {
    both(
        r#"
        effect Ask {
            op ask() i64
        }

        effect Fail {
            op fail(code i64) i64
        }

        fn where() i64 !Ask {
            perform Ask::ask()
        }

        fn boom() i64 !Fail {
            perform Fail::fail(4)
        }

        fn main() i64 {
            handle {
                handle {
                    where()
                } with {
                    Ask::ask() => boom()
                } + 100
            } with {
                Fail::fail(code) => code * 3
            }
        }
    "#,
        &[],
        "12\n",
    );
}

#[test]
fn reentrant_recursion_resolves_each_activation_again() {
    let source = r#"
        effect Ask {
            op ask(n i64) i64
        }

        fn down(n i64) i64 {
            handle {
                if n == 0 { 0 } else { perform Ask::ask(n) + down(n - 1) }
            } with { Ask::ask(k) => resume(k) }
        }

        fn main() i64 {
            down(arg(0))
        }
    "#;
    // Each level performs once, so the result is 1 + 2 + ... + n.
    for (count, sum) in [("0", "0\n"), ("1", "1\n"), ("5", "15\n"), ("12", "78\n")] {
        both(source, &[count], sum);
    }
}

#[test]
fn unhandled_performs_stay_compile_errors() {
    let stderr = compile_error(
        r#"
        effect Fail {
            op fail(code i64) i64
        }

        fn main() i64 {
            handle { perform Fail::fail(1) } with { Fail::fail(code) => resume(0) };
            perform Fail::fail(2)
        }
    "#,
    );
    assert!(stderr.contains("unhandled effect Fail"), "{stderr}");
}

#[test]
fn effectful_helpers_called_outside_any_handler_stay_rejected() {
    let stderr = compile_error(
        r#"
        effect Ask {
            op ask(n i64) i64
        }

        fn helper(n i64) i64 !Ask {
            perform Ask::ask(n)
        }

        fn main() i64 {
            handle { helper(1) } with { Ask::ask(n) => resume(n) };
            helper(2)
        }
    "#,
    );
    assert!(
        stderr.contains("helper performs Ask") && stderr.contains("neither handles nor declares"),
        "{stderr}"
    );
}

#[test]
fn the_benchmark_example_still_prints_its_expected_result() {
    both(include_str!("../bench/v2/effects.sg"), &[], "1000000\n");
}

#[test]
fn formatting_an_effectful_program_is_still_idempotent() {
    let source = counted_counter();
    let parsed = analyze(source).unwrap();
    let formatted = format::format(&parsed.parsed);
    let reparsed = analyze(&formatted).unwrap();
    assert_eq!(format::format(&reparsed.parsed), formatted);
}
