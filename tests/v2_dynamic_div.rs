//! Differential tests for the dynamic-divisor division and remainder
//! lowering: a 32-bit unsigned fast path when both operands fit a
//! non-negative `u32`, with the trapping 64-bit `sdiv`/`srem` fallback,
//! run through both native backends with runtime-supplied arguments.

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
            "sang-v2-dynamic-div-{}-{unique}-{}",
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

/// Boundary pairs around the `u32` fast-path edge, the sign extremes and the
/// zero divisor, differentially checked against the host's truncating
/// arithmetic, which is the semantics of the generated code.
#[test]
fn runtime_divisor_edges_match_host_arithmetic() {
    let dir = TempDir::new();
    let pairs = [
        (0i64, 1i64),
        (1, 1),
        (0xFFFF_FFFF, 1),
        (0xFFFF_FFFF, 0xFFFF_FFFF),
        (0x1_0000_0000, 1),
        (0x8000_0000, 0x8000_0000),
        (0x7FFF_FFFF, 2),
        (0x1_0000, 0xFFFF_FFFF),
        (0xFFFF_FFFF, 0x1_0000),
        (0x1_0000_0000, 0xFFFF_FFFF),
        (i64::MAX, 1),
        (i64::MAX, i64::MAX),
        (1, i64::MAX),
        (i64::MIN, 2),
        (-0x1_0000_0000, 0xFFFF_FFFF),
        (-5, 3),
        (5, -3),
        (-1, 0xFFFF_FFFF),
        (0xFFFF_FFFF, -0xFFFF_FFFF),
        (i64::MIN, i64::MIN),
        (i64::MIN + 1, i64::MIN),
        (i64::MIN + 1, -1),
        (i64::MAX, i64::MIN),
        (i64::MIN, i64::MIN / 7),
        (i64::MAX, -i64::MAX / 13),
    ];
    for (template, op) in [
        ("fn main() i64 { arg(0) / arg(1) }", "div"),
        ("fn main() i64 { arg(0) % arg(1) }", "rem"),
    ] {
        let mut arg_lists = Vec::new();
        let mut expected = Vec::new();
        for (a, b) in pairs {
            arg_lists.push(args(&[&a.to_string(), &b.to_string()]));
            let want = if op == "div" { a / b } else { a % b };
            expected.push(want);
        }
        assert_backends_print_per_arg(&dir, template, &arg_lists, &expected);
    }
}

#[test]
fn constant_dividends_outside_u32_match_host_arithmetic() {
    let dir = TempDir::new();
    let divisors = [i64::MIN, -17, -1, 1, 17, i64::from(u32::MAX), 1 << 32];
    for a in [i64::MIN, -1, 1 << 32, i64::MAX] {
        for op in ["/", "%"] {
            let source = format!("fn main() i64 {{ {a} {op} arg(0) }}");
            let mut arg_lists = Vec::new();
            let mut expected = Vec::new();
            for b in divisors {
                let result = if op == "/" {
                    a.checked_div(b)
                } else {
                    a.checked_rem(b)
                };
                if let Some(value) = result {
                    arg_lists.push(vec![b.to_string()]);
                    expected.push(value);
                }
            }
            assert_backends_print_per_arg(&dir, &source, &arg_lists, &expected);
            if a == i64::MIN {
                assert_backends_error_per_arg(&dir, &source, &[args(&["0"])], "division by zero");
                assert_backends_error_per_arg(
                    &dir,
                    &source,
                    &[args(&["-1"])],
                    "integer division overflow",
                );
            }
        }
    }
}

/// The zero and `i64::MIN / -1` diagnostics keep coming from the
/// checked-division blocks in front of the fast path, in both backends.
#[test]
fn runtime_divisor_diagnostics_stay_exact() {
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) / arg(1) }",
        &[args(&["5", "0"]), args(&["-3", "0"])],
        "division by zero",
    );
    let dir = TempDir::new();
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) % arg(1) }",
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
    assert_backends_error_per_arg(
        &dir,
        "fn main() i64 { arg(0) % arg(1) }",
        &[args(&["-9223372036854775808", "-1"])],
        "integer division overflow",
    );
}

/// The wrap-around linear congruential generator both the Sang program and
/// the host model iterate, so every pair is runtime data no constant path
/// can fold. Returns `(a, b)` for step `i`.
fn lcg_pair(i: i64) -> (i64, i64) {
    let a = i
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let b = i
        .wrapping_mul(2_862_933_555_777_941_757)
        .wrapping_add(3_037_000_493);
    (a, b)
}

/// Pseudo-random dividends and divisors over the whole `i64` range — both
/// operands almost always exceed the `u32` fast path — plus a narrowed
/// variant whose non-negative operands fit the fast path, mixed with small
/// negative dividends that must take the signed fallback. Both backends
/// must print the checksum of the host's own division and remainder.
#[test]
fn random_runtime_pairs_match_host_both_paths() {
    let n = 400i64;
    // No divisor of the sequence may be zero: the checked division would be
    // a runtime diagnostic instead of a printable checksum.
    for i in 0..n {
        assert_ne!(lcg_pair(i).1, 0, "divisor of step {i} is zero");
    }
    for i in 0..n {
        let b = lcg_pair(i).0 % 4_294_967_295 + 1;
        assert_ne!(b, 0, "narrow divisor of step {i} is zero");
    }
    let full_range = "fn main() i64 {
        let n = arg(0);
        mut sum = 0;
        mut i = 0;
        while i < n {
            let a = i * 6364136223846793005 + 1442695040888963407;
            let b = i * 2862933555777941757 + 3037000493;
            sum = sum + a / b + a % b;
            i = i + 1
        }
        sum
    }";
    let full_checksum = (0..n)
        .map(|i| {
            let (a, b) = lcg_pair(i);
            a.wrapping_div(b).wrapping_add(a.wrapping_rem(b))
        })
        .fold(0i64, i64::wrapping_add);
    let dir = TempDir::new();
    assert_backends_print_per_arg(
        &dir,
        full_range,
        &[args(&[&n.to_string()])],
        &[full_checksum],
    );
    // The narrowed generator drives the 32-bit fast path: every dividend
    // and divisor fits a non-negative u32, with the divisor never zero,
    // while the negated dividend exercises the signed fallback alongside.
    let narrow = "fn main() i64 {
        let n = arg(0);
        mut sum = 0;
        mut i = 0;
        while i < n {
            let r = i * 6364136223846793005 + 1442695040888963407;
            let a = r % 4294967296;
            let b = r % 4294967295 + 1;
            let neg = 0 - a % 4294967295;
            sum = sum + a / b + a % b + neg / b + neg % b;
            i = i + 1
        }
        sum
    }";
    let narrow_checksum = (0..n)
        .map(|i| {
            let r = lcg_pair(i).0;
            let a = r % 4_294_967_296;
            let b = r % 4_294_967_295 + 1;
            let neg = -(a % 4_294_967_295);
            a.wrapping_div(b)
                .wrapping_add(a.wrapping_rem(b))
                .wrapping_add(neg.wrapping_div(b))
                .wrapping_add(neg.wrapping_rem(b))
        })
        .fold(0i64, i64::wrapping_add);
    let dir = TempDir::new();
    assert_backends_print_per_arg(&dir, narrow, &[args(&[&n.to_string()])], &[narrow_checksum]);
}

/// A loop-carried divisor forwarded through a block parameter whose
/// predecessors all agree keeps the invariant optimization.
#[test]
fn uniformly_forwarded_parameter_divisor_stays_invariant() {
    let source = "fn main() i64 {
        let base = arg(0);
        let n = arg(1);
        mut sum = 0;
        for i in 0..n {
            let d = if i % 2 == 0 { base } else { base };
            sum = sum + 100 / d
        }
        sum
    }";
    let dir = TempDir::new();
    assert_backends_print_per_arg(&dir, source, &[args(&["5", "6"])], &[120]);
}

/// A block parameter whose predecessors feed A, B, A must not be treated as
/// uniformly A: the mismatch on the middle predecessor is final, so the
/// divisor must take the dynamic path and honor B where it is passed.
#[test]
fn mismatched_predecessor_arguments_are_not_resurrected() {
    let source = "enum Tag { A, B, C }

fn main() i64 {
    let base = arg(0);
    let n = arg(1);
    mut sum = 0;
    for i in 0..n {
        let t = if i % 3 == 0 { Tag::A } else { if i % 3 == 1 { Tag::B } else { Tag::C } };
        let d = match t {
            Tag::A => base,
            Tag::B => 7,
            Tag::C => base,
        };
        sum = sum + 100 / d
    }
    sum
}";
    let dir = TempDir::new();
    // d cycles base, 7, base, ... with base = 5: 20 + 14 + 20 + 14 + 20 + 14.
    assert_backends_print_per_arg(&dir, source, &[args(&["5", "6"])], &[108]);
    // A large base keeps every path outside the u32 fast path: the four
    // base divisions give 0 and the two 7 divisions give 14 each.
    assert_backends_print_per_arg(
        &dir,
        source,
        &[args(&["10000000000", "6"])],
        &[2 * (100 / 7)],
    );
}

/// An A, B order (mismatch on the last predecessor) and a B, A order that
/// never revisits A must both stay on the dynamic path.
#[test]
fn partial_parameter_mismatch_keeps_dynamic_divisor() {
    let source = "enum Tag { A, B }

fn main() i64 {
    let base = arg(0);
    let n = arg(1);
    mut sum = 0;
    for i in 0..n {
        let t = if i % 2 == 0 { Tag::A } else { Tag::B };
        let d = match t {
            Tag::A => base,
            Tag::B => 7,
        };
        sum = sum + 100 / d
    }
    sum
}";
    let dir = TempDir::new();
    // d cycles base, 7, ... with base = 5: 20 + 14 over three pairs.
    assert_backends_print_per_arg(&dir, source, &[args(&["5", "6"])], &[102]);
}

#[test]
fn invariant_divisors_match_signed_edges_and_keep_traps_at_use() {
    let source = "fn main() i64 {
        let b = arg(0); let a = arg(1); let n = arg(2);
        mut sum = 0;
        for i in 0..n {
            let x = a + i;
            sum = sum + (x / b) * 7 + x % b
        }
        sum
    }";
    let mut inputs = Vec::new();
    let mut expected = Vec::new();
    for b in [
        i64::MIN,
        -(1 << 44) - 17,
        -97,
        -8,
        -1,
        1,
        2,
        3,
        8,
        97,
        (1 << 44) + 17,
        i64::MAX,
    ] {
        for a in [
            i64::MIN,
            b.wrapping_neg().wrapping_sub(1),
            -1,
            b.wrapping_sub(1),
            i64::MAX - 1,
        ] {
            let mut sum = 0i64;
            let n = 5;
            for i in 0..n {
                let x = a.wrapping_add(i);
                let Some(q) = x.checked_div(b) else { break };
                sum = sum.wrapping_add(q.wrapping_mul(7)).wrapping_add(x % b);
                if i == n - 1 {
                    inputs.push(vec![b.to_string(), a.to_string(), n.to_string()]);
                    expected.push(sum);
                }
            }
        }
    }
    inputs.push(args(&["0", "9", "0"]));
    expected.push(0);
    let dir = TempDir::new();
    assert_backends_print_per_arg(&dir, source, &inputs, &expected);
    assert_backends_error_per_arg(&dir, source, &[args(&["0", "9", "1"])], "division by zero");
    assert_backends_error_per_arg(
        &dir,
        source,
        &[args(&["-1", "-9223372036854775808", "1"])],
        "integer division overflow",
    );
}
