use sangc::v2::{
    cli::analyze,
    json::{self, Json},
    mir::{MirInst, Terminator},
    syntax::BinOp,
    verify::{self, Verdict},
};
use std::fs;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Temp(std::path::PathBuf);

impl Temp {
    fn new(source: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-verify-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("input.sg"), source).unwrap();
        Self(dir)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sangc"));
        cmd.current_dir(&self.0).args(["v2", "verify", "input.sg"]);
        cmd
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn report(out: Output, ok: bool) -> Json {
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        out.status.code(),
        Some(i32::from(!ok)),
        "{text} {:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc = json::parse(&text).unwrap();
    assert_eq!(doc.get("ok"), Some(&Json::Bool(ok)), "{text}");
    assert_eq!(doc.get("diagnostics"), Some(&Json::Arr(vec![])), "{text}");
    doc
}

fn run(source: &str, opt: bool, ok: bool) -> Vec<Json> {
    let temp = Temp::new(source);
    let mut cmd = temp.command();
    if opt {
        cmd.arg("--opt-check");
    }
    let doc = report(cmd.arg("--json").output().unwrap(), ok);
    doc.get("checks").unwrap().as_array().unwrap().to_vec()
}

fn field<'a>(check: &'a Json, key: &str) -> &'a str {
    check.get(key).unwrap().as_str().unwrap()
}

#[test]
fn guarded_division_and_remainder_merge_locals_and_block_arguments() {
    let checks = run(
        r#"
fn safe(x, y i64, flip bool) i64 {
    mut d = 2;
    if y > 0 { d = y; }
    let a = if flip { -x } else { x };
    if y != 0 && y != -1 { a / y } else { a % d }
}
"#,
        true,
        true,
    );
    assert_eq!(checks.len(), 2);
    assert_eq!(field(&checks[0], "function"), "safe");
    assert_eq!(field(&checks[0], "kind"), "safety");
    assert_eq!(field(&checks[1], "kind"), "opt-check");
    assert!(checks
        .iter()
        .all(|c| field(c, "verdict") == "verified" && field(c, "detail").is_empty()));
}

#[test]
fn division_by_zero_has_concrete_input_and_preserved_trap() {
    let checks = run("fn bad(d i64) i64 { 42 / d }", true, false);
    assert_eq!(field(&checks[0], "verdict"), "counterexample");
    assert_eq!(field(&checks[0], "detail"), "p0=0, trap=division by zero");
    assert_eq!(field(&checks[1], "verdict"), "verified");
}

#[test]
fn signed_overflow_for_div_and_rem_has_a_minimum_witness() {
    for op in ["/", "%"] {
        let checks = run(&format!("fn bad(x i64) i64 {{ x {op} -1 }}"), false, false);
        assert_eq!(field(&checks[0], "verdict"), "counterexample");
        assert_eq!(
            field(&checks[0], "detail"),
            format!("p0={}, trap=signed division overflow", i64::MIN)
        );
    }
}

#[test]
fn propagated_traps_respect_short_circuit_and_argument_identity() {
    let checks = run(
        r#"
fn helper(d i64) i64 { 4 % d }
fn main() i64 { if arg(0) != 0 && helper(arg(0)) == 0 { 1 } else { 2 } }
"#,
        true,
        false,
    );
    assert_eq!(field(&checks[0], "verdict"), "counterexample");
    assert!(checks[1..]
        .iter()
        .all(|c| field(c, "verdict") == "verified"));
    let checks = run("fn main() i64 { 1 / arg(0) }", false, false);
    assert_eq!(field(&checks[0], "detail"), "arg0=0, trap=division by zero");
}

#[test]
fn real_constant_algebraic_affine_and_bounded_rewrites() {
    let source = r#"
fn sum(n, a, b, seed i64) i64 {
    mut acc = seed;
    for i in 0..n { acc += a * i + b; }
    acc
}
fn mix(x i64) i64 { bit_xor(bit_or(bit_and(x * 8, -1), 0), 0) + (x - x) }
fn fold(x i64) i64 {
    mut v = x;
    for i in 1..4 { v = bit_xor(v, i); }
    v
}
fn main() i64 { mix((20 + 1) * 2) }
"#;
    let optimized = analyze(source).unwrap().mir;
    let sum = &optimized.functions[0];
    assert!(sum
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|inst| matches!(inst, MirInst::Binary { op: BinOp::Rem, .. })));
    let checks = run(source, true, true);
    assert_eq!(checks.len(), 8);
    assert!(checks.iter().all(|c| field(c, "verdict") == "verified"));
}

#[test]
fn translation_validation_finds_value_and_trap_mismatches() {
    for (before, after) in [
        ("x + 1", "x - 1"),
        ("0 / x", "0"),
        ("1 / 0", "(-9223372036854775807 - 1) % -1"),
        ("if x == 0 { 7 } else { 0 }", "if x == 0 { 7 } else { 1 }"),
    ] {
        let program =
            |expr: &str| analyze(&format!("fn main() i64 {{ let x = arg(0); {expr} }}")).unwrap();
        let source = program(before);
        let changed = program(after);
        let checks = verify::check(&source.hir, Some(&changed.mir)).unwrap();
        assert!(
            matches!(checks[1].verdict, Verdict::Counterexample(_)),
            "{checks:?}"
        );
    }
}

#[test]
fn changing_the_runtime_error_code_breaks_equivalence() {
    let mut program = analyze("fn main() i64 { 1 / 0 }").unwrap();
    assert!(program.mir.functions[0]
        .blocks
        .iter()
        .any(|b| matches!(b.terminator, Some(Terminator::RuntimeError { code: 1 }))));
    for block in &mut program.mir.functions[0].blocks {
        if let Some(Terminator::RuntimeError { code }) = &mut block.terminator {
            *code = 2;
        }
    }
    let checks = verify::check(&program.hir, Some(&program.mir)).unwrap();
    assert!(matches!(checks[1].verdict, Verdict::Counterexample(_)));
}

#[test]
fn raw_division_without_a_guard_still_has_preconditions() {
    for (divisor, expected) in [(0, "division by zero"), (-1, "signed division overflow")] {
        let mut program = analyze("fn main() i64 { let x = arg(0); if x == -9223372036854775807 - 1 { x / 2 } else { 0 } }").unwrap();
        for inst in program.mir.functions[0]
            .blocks
            .iter_mut()
            .flat_map(|b| &mut b.instructions)
        {
            if let MirInst::Const { value, .. } = inst {
                if *value == 2 {
                    *value = divisor;
                }
            }
        }
        let checks = verify::check(&program.hir, Some(&program.mir)).unwrap();
        assert!(
            matches!(&checks[1].verdict, Verdict::Counterexample(s) if s.contains(expected)),
            "{checks:?}"
        );
    }
}

#[test]
fn an_incorrect_affine_reduction_has_a_witness() {
    let mut program =
        analyze("fn sum(n i64) i64 { mut s = 0; for i in 0..n { s += i; } s } fn main() i64 { 0 }")
            .unwrap();
    let sum = &mut program.mir.functions[0];
    let inst = sum
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
        .find(|inst| matches!(inst, MirInst::Binary { op: BinOp::Rem, .. }))
        .unwrap();
    if let MirInst::Binary { op, .. } = inst {
        *op = BinOp::BitAnd;
    }
    let checks = verify::check(&program.hir, Some(&program.mir)).unwrap();
    assert!(
        matches!(&checks[1].verdict, Verdict::Counterexample(s) if s.contains("p0=")),
        "{checks:?}"
    );
}

#[test]
fn unsupported_constructs_are_unknown() {
    for source in [
        "fn main() i64 { while true {} 0 }",
        "fn main() i64 !io { write_byte(65) }",
        "fn f(n i64) i64 { mut v = 0; for i in 0..n { v += i * i; } v }",
        "fn f(x f64) f64 { x + 1.0 }",
        "fn f(x i64) i64 { f(x) }",
    ] {
        let checks = run(source, true, false);
        assert!(
            checks.iter().all(|c| field(c, "verdict") == "unknown"),
            "{checks:?}"
        );
    }
}

#[test]
fn missing_solver_never_proves_even_a_constant() {
    let temp = Temp::new("fn main() i64 { 42 }");
    let out = temp.command().env("PATH", &temp.0).output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8(out.stdout).unwrap().contains("unknown"));
}

#[cfg(unix)]
#[test]
fn solver_errors_partial_models_and_timeouts_fail_closed() {
    use std::os::unix::fs::PermissionsExt;
    let temp = Temp::new("fn main() i64 { 42 }");
    let solver = temp.0.join("z3");
    for script in [
        "echo unknown",
        "echo unsat; echo extra",
        "echo unsat; echo warning >&2",
        "echo unsat; exit 1",
        "echo sat; echo '((trap #x01))'",
        "echo sat; echo '((trap #x0000000000000000))'",
        "exec /bin/sleep 30",
    ] {
        fs::write(&solver, format!("#!/bin/sh\nread -r first\n{script}\n")).unwrap();
        fs::set_permissions(&solver, fs::Permissions::from_mode(0o700)).unwrap();
        let start = std::time::Instant::now();
        let out = temp
            .command()
            .env("PATH", &temp.0)
            .arg("--json")
            .output()
            .unwrap();
        assert!(start.elapsed().as_secs() < 15);
        let doc = report(out, false);
        let check = &doc.get("checks").unwrap().as_array().unwrap()[0];
        assert_eq!(field(check, "verdict"), "unknown");
    }
}
