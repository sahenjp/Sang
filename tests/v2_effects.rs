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
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Compile and execute the same source through the JIT and through the native
/// object backend, which must agree.
fn both(source: &str, expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-effects-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir)
            .arg("v2")
            .args(args)
            .output()
            .unwrap()
    };
    assert_eq!(success(cli(&["run", "main.sg"])), expected);
    success(cli(&["build", "main.sg", "-o", "program"]));
    assert_eq!(
        success(Command::new(dir.join("program")).output().unwrap()),
        expected
    );
    fs::remove_dir_all(dir).unwrap();
}

fn compile_error(source: &str) -> String {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-effects-error-{}-{}",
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
    fs::remove_dir_all(dir).unwrap();
    stderr
}

#[test]
fn effects_example_runs_identically_in_the_jit_and_a_built_binary() {
    both(include_str!("../examples/v2/effects.sg"), "1801\n");
}

#[test]
fn an_aborting_handler_replaces_the_rest_of_the_block() {
    both(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn div_safe(a, b i64) i64 !Fail {
    if b == 0 {
        perform Fail::fail(b - 1)
    } else {
        a / b
    }
}

fn main() i64 {
    handle {
        div_safe(84, 2) + div_safe(9, 0) + 1000
    } with {
        Fail::fail(code) => 0 - code
    }
}
"#,
        // 42 when the divisor holds, then `1` from the aborted block; the
        // trailing `+ 1000` never runs.
        "1\n",
    );
}

#[test]
fn a_resuming_handler_threads_state_and_writes_it_back() {
    both(
        r#"
effect State {
    op get() i64
    op set(value i64) i64
}

fn add(n i64) i64 !State {
    let current = perform State::get();
    perform State::set(current + n)
}

fn main() i64 {
    mut total = 0;
    let inside = handle {
        add(7);
        add(35);
        perform State::get()
    } with {
        State::get() => resume(total),
        State::set(value) => { total = value; resume(0) }
    };
    inside * 100 + total
}
"#,
        "4242\n",
    );
}

#[test]
fn resume_returns_through_every_recursive_frame() {
    both(
        r#"
effect Ask {
    op ask(n i64) i64
}

fn deep(n i64) i64 !Ask {
    if n == 0 { 0 } else { perform Ask::ask(n) + deep(n - 1) }
}

fn main() i64 {
    handle {
        deep(4)
    } with {
        Ask::ask(n) => resume(n * 2)
    }
}
"#,
        "20\n",
    );
}

#[test]
fn nested_handlers_unwind_only_the_aborting_frame() {
    both(
        r#"
effect Fail {
    op fail(code i64) i64
}

effect Ask {
    op ask() i64
}

fn risky(n i64) i64 !Fail {
    if n > 2 { perform Fail::fail(n) } else { n }
}

fn question() i64 !Ask {
    perform Ask::ask()
}

fn main() i64 {
    handle {
        handle {
            risky(9) + question()
        } with {
            Ask::ask() => resume(5)
        } + 1000
    } with {
        Fail::fail(code) => code * 10
    }
}
"#,
        "90\n",
    );
}

#[test]
fn an_arm_can_abort_to_a_handler_further_out() {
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
        // The inner arm aborts, so neither the `+ 100` nor the inner handle's
        // own result survives.
        "12
",
    );
}

#[test]
fn unreachable_branches_do_not_disturb_a_handler_frame() {
    // The `if 0 == 1` arm is folded away after lowering, which renumbers blocks
    // and must keep each handler's unwind target pointing at its own block.
    both(
        r#"
effect Ask {
    op ask() i64
}

fn main() i64 {
    let a = handle {
        1 + 2
    } with {
        Ask::ask() => resume(4)
    };
    if 0 == 1 { 99 } else { a }
}
"#,
        "3
",
    );
    both(
        r#"
effect Ask {
    op ask() i64
}

fn where() i64 !Ask {
    perform Ask::ask()
}

fn main() i64 {
    let a = handle {
        where() + 1
    } with {
        Ask::ask() => resume(4)
    };
    if 0 == 1 { 99 } else { a }
}
"#,
        "5
",
    );
}

#[test]
fn abandoning_a_handler_keeps_the_callers_own_buffers_valid() {
    both(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn risky(n i64) i64 !Fail {
    if n == 0 { perform Fail::fail(3) } else { n }
}

fn main() i64 {
    let keep = buffer(2, 5);
    let abandoned = handle {
        let scratch = buffer(1, 1);
        keep[0] + risky(0) + scratch[0]
    } with {
        Fail::fail(code) => code
    };
    abandoned * 100 + keep[1]
}
"#,
        // The abandoned block drops `scratch`; `keep` is still owned by `main`
        // and is freed normally at the end.
        "305
",
    );
}

#[test]
fn check_compiles_an_effectful_program_without_running_it() {
    let source = r#"
effect Fail {
    op fail(code i64) i64
}

fn div_safe(a, b i64) i64 !Fail {
    if b == 0 { perform Fail::fail(1) } else { a / b }
}

fn main() i64 {
    handle { div_safe(6, 2) } with { Fail::fail(code) => 0 - code }
}
"#;
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-effects-check-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    success(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir)
            .args(["v2", "check", "main.sg"])
            .output()
            .unwrap(),
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn an_unhandled_effect_is_a_compile_error() {
    let stderr = compile_error(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn main() i64 {
    perform Fail::fail(1)
}
"#,
    );
    assert!(stderr.contains("unhandled effect Fail"), "{stderr}");
}

#[test]
fn performing_without_declaring_the_effect_is_a_compile_error() {
    let stderr = compile_error(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn div_safe(a, b i64) i64 {
    if b == 0 { perform Fail::fail(1) } else { a / b }
}

fn main() i64 { div_safe(1, 0) }
"#,
    );
    assert!(stderr.contains("unhandled effect Fail"), "{stderr}");
    assert!(stderr.contains("declared !Fail"), "{stderr}");
}

#[test]
fn calling_an_effectful_function_needs_a_handler_or_a_declaration() {
    let stderr = compile_error(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn div_safe(a, b i64) i64 !Fail {
    if b == 0 { perform Fail::fail(1) } else { a / b }
}

fn main() i64 { div_safe(1, 0) }
"#,
    );
    assert!(
        stderr.contains("div_safe performs Fail")
            && stderr.contains("neither handles nor declares"),
        "{stderr}"
    );
}

#[test]
fn main_cannot_declare_effects() {
    let stderr = compile_error(
        r#"
effect Fail {
    op fail(code i64) i64
}

fn main() i64 !Fail { 0 }
"#,
    );
    assert!(stderr.contains("main cannot declare effects"), "{stderr}");
}

#[test]
fn a_handler_must_cover_every_operation() {
    let stderr = compile_error(
        r#"
effect State {
    op get() i64
    op set(value i64) i64
}

fn main() i64 {
    handle { 1 } with {
        State::get() => resume(0)
    }
}
"#,
    );
    assert!(stderr.contains("handle must handle State::set"), "{stderr}");
}

#[test]
fn resume_must_be_the_last_expression_of_an_arm() {
    let stderr = compile_error(
        r#"
effect Ask {
    op ask() i64
}

fn main() i64 {
    handle { 1 } with {
        Ask::ask() => { let x = resume(1); x }
    }
}
"#,
    );
    assert!(
        stderr.contains("resume must be the last expression"),
        "{stderr}"
    );
}

#[test]
fn an_effect_cannot_be_performed_inside_its_own_handler() {
    let stderr = compile_error(
        r#"
effect Ask {
    op ask() i64
}

fn main() i64 {
    handle { 1 } with {
        Ask::ask() => resume(perform Ask::ask())
    }
}
"#,
    );
    assert!(
        stderr.contains("cannot be performed inside its own handler"),
        "{stderr}"
    );
}

#[test]
fn formatting_an_effectful_program_is_idempotent() {
    let source = include_str!("../examples/v2/effects.sg");
    let parsed = analyze(source).unwrap();
    let formatted = format::format(&parsed.parsed);
    let reparsed = analyze(&formatted).unwrap();
    assert_eq!(format::format(&reparsed.parsed), formatted);
    // The declarations the formatter must round-trip.
    assert!(formatted.contains("effect Fail {"), "{formatted}");
    assert!(formatted.contains("i64 !Fail"), "{formatted}");
    assert!(formatted.contains("perform State::set"), "{formatted}");
    assert!(formatted.contains("resume(total)"), "{formatted}");
}
