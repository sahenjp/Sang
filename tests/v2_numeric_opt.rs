//! Numerical differential tests for the Cranelift backend's inlined buffer
//! bounds checks and exact strength reduction of constant divisors, run
//! through both native backends with runtime-supplied arguments.

use std::{
    fs,
    path::PathBuf,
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
            "sang-v2-numeric-opt-{}-{unique}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// One runtime invocation: the argument list handed to `arg(n)`.
type Args = Vec<String>;

fn write_source(dir: &TempDir, source: &str) {
    fs::write(dir.0.join("main.sg"), source).unwrap();
}

fn jit(dir: &TempDir, args: &Args) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sangc"));
    command
        .arg("v2")
        .current_dir(&dir.0)
        .args(["run", "main.sg", "--"])
        .args(args);
    command.output().unwrap()
}

/// Builds the source once and returns a runner for the AOT binary.
fn aot(dir: &TempDir) -> impl FnMut(&Args) -> Output + '_ {
    let build = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("v2")
        .current_dir(&dir.0)
        .args(["build", "main.sg", "-o", "program"])
        .output()
        .unwrap();
    assert!(build.status.success(), "aot build: {}", stderr(&build));
    move |args: &Args| {
        Command::new(dir.0.join("program"))
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap()
    }
}

/// Runs the source once per argument list in the JIT and once per argument
/// list in a freshly built AOT binary, asserting the printed result both
/// times.
fn assert_backends_print_per_arg(
    dir: &TempDir,
    source: &str,
    arg_lists: &[Args],
    expected: &[i64],
) {
    assert_eq!(arg_lists.len(), expected.len());
    write_source(dir, source);
    for (args, want) in arg_lists.iter().zip(expected) {
        let out = jit(dir, args);
        assert!(
            out.status.success(),
            "jit {source} with {args:?}: {}",
            stderr(&out)
        );
        assert_eq!(
            stdout(&out),
            format!("{want}\n"),
            "jit {source} with {args:?}"
        );
    }
    let mut aot = aot(dir);
    for (args, want) in arg_lists.iter().zip(expected) {
        let out = aot(args);
        assert!(out.status.success(), "aot {source} with {args:?}");
        assert_eq!(
            stdout(&out),
            format!("{want}\n"),
            "aot {source} with {args:?}"
        );
    }
}

/// Asserts both backends exit with the given runtime diagnostic instead of a
/// crash, for every provided argument list.
fn assert_backends_error_per_arg(dir: &TempDir, source: &str, arg_lists: &[Args], message: &str) {
    write_source(dir, source);
    for args in arg_lists {
        let out = jit(dir, args);
        assert_eq!(out.status.code(), Some(1), "jit {source} with {args:?}");
        assert!(stdout(&out).is_empty(), "jit {source} with {args:?}");
        let error = stderr(&out);
        assert!(
            error.contains(message),
            "jit {source} with {args:?}: {error}"
        );
        assert!(!error.contains("panicked"), "jit {source} with {args:?}");
    }
    let mut aot = aot(dir);
    for args in arg_lists {
        let out = aot(args);
        assert_eq!(out.status.code(), Some(1), "aot {source} with {args:?}");
        assert!(stdout(&out).is_empty(), "aot {source} with {args:?}");
        let error = stderr(&out);
        assert!(
            error.contains(message),
            "aot {source} with {args:?}: {error}"
        );
        assert!(!error.contains("panicked"), "aot {source} with {args:?}");
    }
}

fn args(values: &[&str]) -> Args {
    values.iter().map(|value| value.to_string()).collect()
}

/// Cover powers of two, reciprocal cases, unit divisors, and the signed
/// extremes. The host's checked arithmetic supplies the expected results.
#[test]
fn constant_divisors_match_host_arithmetic_on_edges() {
    let dir = TempDir::new();
    for c in [
        1i64,
        2,
        3,
        17,
        4096,
        65537,
        i64::MAX,
        -1,
        -2,
        -17,
        -65537,
        -i64::MAX,
        i64::MIN,
    ] {
        for (template, op) in [
            ("fn main() i64 { arg(0) / C }", "div"),
            ("fn main() i64 { arg(0) % C }", "rem"),
        ] {
            let source = template.replace('C', &c.to_string());
            let mut arg_lists = Vec::new();
            let mut expected = Vec::new();
            for a in [
                i64::MIN,
                i64::MIN + 1,
                c.wrapping_neg(),
                -1,
                0,
                1,
                c.wrapping_sub(1),
                c,
                c.wrapping_add(1),
                123456789,
                i64::MAX,
            ] {
                let Some(want) = (if op == "div" {
                    a.checked_div(c)
                } else {
                    a.checked_rem(c)
                }) else {
                    continue; // The overflow diagnostic has its own test below.
                };
                arg_lists.push(vec![a.to_string()]);
                expected.push(want);
            }
            assert_backends_print_per_arg(&dir, &source, &arg_lists, &expected);
        }
    }
}

/// Divisors that can trap keep the checked-division blocks, so every
/// diagnostic is still produced for literal and runtime divisors.
#[test]
fn division_traps_remain_runtime_diagnostics() {
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) / 0 }",
        &[args(&["5"]), args(&["0"]), args(&["-3"])],
        "division by zero",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) % 0 }",
        &[args(&["5"]), args(&["-1"])],
        "division by zero",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { -9223372036854775808 / -1 }",
        &[args(&["0"])],
        "integer division overflow",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) / -1 }",
        &[args(&["-9223372036854775808"])],
        "integer division overflow",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) % -1 }",
        &[args(&["-9223372036854775808"])],
        "integer division overflow",
    );
    // Runtime operands preserve the same diagnostics and truncation.
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) / arg(1) }",
        &[args(&["5", "0"])],
        "division by zero",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) / arg(1) }",
        &[args(&["-9223372036854775808", "-1"])],
        "integer division overflow",
    );
    let dir = TempDir::new();
    assert_backends_print_per_arg(
        &dir,
        "fn main() i64 { arg(0) / arg(1) + arg(0) % arg(1) }",
        &[
            args(&["7", "2"]),
            args(&["-7", "2"]),
            args(&["9", "-4"]),
            args(&["-9", "-4"]),
        ],
        &[4, -4, -1, 1],
    );
}

/// The inlined buffer checks accept the exact in-bounds range and delegate
/// every failure to the runtime helper with its unchanged diagnostics.
#[test]
fn buffer_access_keeps_exact_bounds() {
    let dir = TempDir::new();
    let source = "fn main() i64 {
        let n = arg(0);
        mut b = buffer(n, 0);
        b[0] = 17;
        b[n - 1] = 23;
        b[0] + b[n - 1] + len(b)
    }";
    assert_backends_print_per_arg(
        &dir,
        source,
        &[args(&["1"]), args(&["2"]), args(&["5"]), args(&["9"])],
        &[47, 42, 45, 49],
    );

    let dir = TempDir::new();
    let source = "fn main() i64 {
        let n = arg(0);
        mut b = buffer(n, 7);
        mut sum = 0;
        for i in 0..n {
            b[i] = i % 17 - i / 23;
            sum = sum + b[i]
        }
        sum
    }";
    let cases = [1i64, 2, 17, 64, 1000];
    let arg_lists: Vec<Args> = cases.iter().map(|n| vec![n.to_string()]).collect();
    let expected: Vec<i64> = cases
        .iter()
        .map(|&n| (0..n).map(|i| i % 17 - i / 23).sum())
        .collect();
    assert_backends_print_per_arg(&dir, source, &arg_lists, &expected);
}

#[test]
fn buffer_out_of_bounds_stays_a_runtime_diagnostic() {
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { let b = buffer(arg(0), 0); b[arg(0)] }",
        &[args(&["5"]), args(&["1"]), args(&["0"])],
        "index out of bounds",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { let b = buffer(arg(0), 0); b[-1] }",
        &[args(&["5"])],
        "index out of bounds",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { mut b = buffer(arg(0), 0); b[arg(0)] = 9; 1 }",
        &[args(&["5"]), args(&["0"])],
        "index out of bounds",
    );
    // An empty buffer has no valid index, including zero.
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { let b = buffer(0, 0); b[0] }",
        &[args(&["0"])],
        "index out of bounds",
    );
    // The last valid index is accepted by both the fast path and the checks.
    let dir = TempDir::new();
    assert_backends_print_per_arg(
        &dir,
        "fn main() i64 { mut b = buffer(4, 0); b[3] = 41; b[3] }",
        &[args(&["0"])],
        &[41],
    );
}

/// A whole numeric program on runtime inputs, differentially checked against
/// the same computation written directly against host arithmetic.
#[test]
fn numeric_loops_match_the_host_on_runtime_inputs() {
    let dir = TempDir::new();
    let source = "fn dot(a, b [i64]) i64 {
        mut sum = 0;
        for i in 0..len(a) {
            sum = sum + a[i] * b[i]
        }
        sum
    }
    fn main() i64 {
        let n = arg(0);
        mut a = buffer(n, 0);
        mut b = buffer(n, 0);
        for i in 0..n {
            a[i] = i % 17;
            b[i] = i % 23
        }
        dot(a, b)
    }";
    let cases = [1i64, 2, 17, 256, 1000];
    let arg_lists: Vec<Args> = cases.iter().map(|n| vec![n.to_string()]).collect();
    let expected: Vec<i64> = cases
        .iter()
        .map(|&n| (0..n).map(|i| (i % 17) * (i % 23)).sum())
        .collect();
    assert_backends_print_per_arg(&dir, source, &arg_lists, &expected);
}

#[test]
fn forward_fresh_buffer_elements_in_store_order() {
    let source = "fn reduce(y, x [i64]) i64 {
        mut state = 7;
        for j in 0..len(x) { state = state * 3 + x[j] - y[j] + j }
        state
    }
    fn main() i64 {
        let n = arg(0); let scale = arg(1);
        mut a = buffer(n, 0); mut b = buffer(n, 0);
        for i in 0..n { b[i] = i + scale; a[i] = scale * i }
        reduce(b, a)
    }";
    use sangc::v2::{hir, mir, syntax};
    let parsed = syntax::parse(source).unwrap();
    let program = mir::build(&hir::lower(&parsed.program).unwrap()).unwrap();
    let main = program.functions.iter().find(|f| f.name == "main").unwrap();
    assert!(!main
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|inst| matches!(
            inst,
            mir::MirInst::BufferStore { .. } | mir::MirInst::Call { .. }
        )));
    let dir = TempDir::new();
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for n in [0i64, 1, 31] {
        for scale in [-7i64, 0, i64::MAX] {
            inputs.push(vec![n.to_string(), scale.to_string()]);
            expected.push((0..n).fold(7i64, |state, i| {
                state
                    .wrapping_mul(3)
                    .wrapping_add(scale.wrapping_mul(i))
                    .wrapping_sub(i.wrapping_add(scale))
                    .wrapping_add(i)
            }));
        }
    }
    assert_backends_print_per_arg(&dir, source, &inputs, &expected);
    assert_backends_error_per_arg(&dir, source, &[args(&["-1", "0"])], "invalid buffer size");
    let shorter = source.replace("b = buffer(n,", "b = buffer(n - 1,");
    assert_backends_error_per_arg(&dir, &shorter, &[args(&["3", "0"])], "index out of bounds");
    let shifted = source.replace("y[j]", "y[j + 1]");
    assert_backends_error_per_arg(&dir, &shifted, &[args(&["3", "0"])], "index out of bounds");
    // A fault in a later producer iteration precedes every consumer operation.
    for op in ["/", "%"] {
        let trapping = source
            .replace("i + scale;", "-9223372036854775808 / (i - 3);")
            .replace("state * 3", &format!("state {op} j"));
        assert_backends_error_per_arg(
            &dir,
            &trapping,
            &[args(&["3", "0"])],
            "integer division overflow",
        );
    }
}

#[test]
fn fold_observes_the_materialized_buffer() {
    let dir = TempDir::new();
    let input = [args(&["3"])];
    for (producer, expected) in [
        // Only slot zero is overwritten. The other two retain their fill.
        ("for i in 0..n { a[0] = i }", 16),
        // The final element retains its fill because the bounds differ.
        ("for i in 0..n - 1 { a[i] = i }", 8),
        // The next element is read before that slot is overwritten.
        ("for i in 0..n { a[i] = a[(i + 1) % n] + 1 }", 25),
        // A write between producer and consumer must be visible to the fold.
        ("for i in 0..n { a[i] = i }; a[1] = 20", 22),
    ] {
        let source = format!(
            "fn reduce(a [i64]) i64 {{
            mut s = 0; for j in 0..len(a) {{ s = s + a[j] }} s
        }}
        fn main() i64 {{
            let n = arg(0); mut a = buffer(n, 7);
            {producer}
            reduce(a)
        }}"
        );
        assert_backends_print_per_arg(&dir, &source, &input, &[expected]);
    }
}

#[test]
fn duplicate_stores_leave_the_other_allocation_unfilled() {
    let source = "fn reduce(a, b [i64]) i64 {
        mut s = 0; for j in 0..len(a) { s = s + a[j] - b[j] } s
    }
    fn main() i64 {
        let n = arg(0);
        let b = buffer(n, 7); mut a = buffer(n, 0);
        for i in 0..n { a[i] = i; a[i] = 10 + i }
        reduce(a, b)
    }";
    assert_backends_print_per_arg(&TempDir::new(), source, &[args(&["3"])], &[12]);

    // A valid producer for a alone still cannot supply b's initial fill.
    let missing = source.replace("a[i] = i; ", "");
    assert_backends_print_per_arg(&TempDir::new(), &missing, &[args(&["3"])], &[12]);

    // With only a passed, forwarding its last store would give the same sum.
    // Check the distinct-store gate independently of the missing value for b.
    let duplicate = source.replace("reduce(a, b)", "reduce(a, a)");
    assert_unfused_reduce(&duplicate);
}

fn assert_unfused_reduce(source: &str) {
    use sangc::v2::{hir, mir, syntax};
    let parsed = syntax::parse(source).unwrap();
    let program = mir::build(&hir::lower(&parsed.program).unwrap()).unwrap();
    let main = program.functions.iter().find(|f| f.name == "main").unwrap();
    let instructions = main.blocks.iter().flat_map(|block| &block.instructions);
    assert!(instructions
        .clone()
        .any(|inst| matches!(inst, mir::MirInst::BufferStore { .. })));
    assert!(instructions
        .clone()
        .any(|inst| matches!(inst, mir::MirInst::Call { function, .. } if function == "reduce")));
}

#[test]
fn fold_reads_both_aliased_parameters_from_the_same_buffer() {
    let source = "fn reduce(a, b [i64]) i64 {
        mut s = 0; for j in 0..len(a) { s = s + a[j] * 2 - b[j] } s
    }
    fn main() i64 {
        let n = arg(0);
        mut x = buffer(n, 0); mut y = buffer(n, 0);
        for i in 0..n { x[i] = 10 + i; y[i] = 100 + i }
        reduce(x, x)
    }";
    let dir = TempDir::new();
    let input = [args(&["3"])];
    assert_backends_print_per_arg(&dir, source, &input, &[33]);

    // The second parameter observes the final store even on the first iteration.
    let reads_last = source.replace("b[j]", "b[len(b) - 1]");
    assert_unfused_reduce(&reads_last);
    assert_backends_print_per_arg(&dir, &reads_last, &input, &[30]);
}

#[test]
fn mixed_plain_and_compound_stores_keep_the_fold_separate() {
    let source = "fn reduce(a, b [i64]) i64 {
        mut s = 0; for j in 0..len(a) { s = s + a[j] + b[j] } s
    }
    fn main() i64 {
        let n = arg(0);
        mut x = buffer(n, 10); mut y = buffer(n, 20);
        for i in 0..n { x[i] = i; y[i] += i }
        reduce(x, y)
    }";
    assert_unfused_reduce(source);
    assert_backends_print_per_arg(&TempDir::new(), source, &[args(&["3"])], &[66]);
}

#[test]
fn compound_buffer_stores_read_the_previous_element() {
    let source = "fn reduce(a [i64]) i64 {
        mut sum = 0; for j in 0..len(a) { sum = sum + a[j] } sum
    }
    fn main() i64 {
        let n = arg(0); mut a = buffer(n, 10);
        for i in 0..n { a[i] += i }
        reduce(a)
    }";
    let dir = TempDir::new();
    let input = [args(&["3"])];
    assert_backends_print_per_arg(&dir, source, &input, &[33]);
    let division = source.replace("+=", "/=");
    assert_backends_error_per_arg(&dir, &division, &input, "division by zero");
}
