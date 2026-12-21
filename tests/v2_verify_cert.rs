use sangc::v2::cli::analyze_lib;
use sangc::v2::verify::export::Export;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Temp(PathBuf);

use std::sync::atomic::{AtomicUsize, Ordering};

static TEMP_ID: AtomicUsize = AtomicUsize::new(0);

impl Temp {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "sang-verify-cert-{}-{tag}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn export_all(source: &str) -> (Temp, Vec<Export>) {
    let temp = Temp::new("export");
    let analysis = analyze_lib(source).unwrap();
    let exports = sangc::v2::verify::export::export(&analysis.hir, &temp.0).unwrap();
    (temp, exports)
}

fn certified<'a>(exports: &'a [Export]) -> Vec<&'a Export> {
    exports.iter().filter(|e| e.result.is_ok()).collect()
}

fn unsupported<'a>(exports: &'a [Export]) -> Vec<&'a Export> {
    exports.iter().filter(|e| e.result.is_err()).collect()
}

fn lake_lean(cert: &Path) -> Option<Output> {
    let lean_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("verify/lean");
    if !lean_dir.join("lean-toolchain").is_file() {
        return None;
    }
    let mut cmd = Command::new("lake");
    cmd.args(["env", "lean"])
        .current_dir(&lean_dir)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .arg(cert);
    cmd.output().ok()
}

/// Kernel-checks an emitted certificate: clean compile, zero sorry, and
/// axioms restricted to the trusted set (enforced by `#audit_axioms`).
fn kernel_check(cert: &Path) {
    let Some(out) = lake_lean(cert) else {
        eprintln!("skipping kernel check: lake or verify/lean not available");
        return;
    };
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success(),
        "certificate {} failed to kernel-check:\n{text}",
        cert.display()
    );
    assert!(
        !text.contains("sorry"),
        "certificate {} uses sorry:\n{text}",
        cert.display()
    );
    let axiom_lines: Vec<&str> = text
        .lines()
        .filter(|line| line.contains("depends on axioms"))
        .collect();
    assert!(
        !axiom_lines.is_empty(),
        "certificate {} reported no axiom audit:\n{text}",
        cert.display()
    );
    for line in axiom_lines {
        assert!(
            !line.contains("sorryAx")
                && line.contains("propext")
                && line.contains("Classical.choice")
                && line.contains("Quot.sound"),
            "unexpected axiom set: {line}"
        );
    }
}

fn check_all(temp: &Temp, exports: &[Export]) {
    for e in certified(exports) {
        kernel_check(&temp.0.join(e.result.as_ref().unwrap()));
    }
}

const GUARDED_DIVISION: &str = r#"
fn safe(x, y i64) i64 {
    let d = if y > 0 { y } else { 2 };
    if y != 0 && y != -1 { x / y } else { x % d }
}
"#;

#[test]
fn guarded_division_gets_a_kernel_checked_certificate() {
    let (temp, exports) = export_all(GUARDED_DIVISION);
    assert_eq!(exports.len(), 1);
    assert_eq!(exports[0].function, "safe");
    assert!(exports[0].result.is_ok(), "{:?}", exports[0].result);
    check_all(&temp, &exports);
}

#[test]
fn affine_loop_reductions_get_closed_form_certificates() {
    let source = r#"
fn sum(n, a, b, seed i64) i64 {
    mut acc = seed;
    for i in 0..n { acc += a * i + b; }
    acc
}
fn tri(n i64) i64 { mut s = 0; for i in 0..n { s += i; } s }
"#;
    let (temp, exports) = export_all(source);
    assert_eq!(certified(&exports).len(), 2, "{exports:?}");
    check_all(&temp, &exports);
}

#[test]
fn calls_inline_and_small_loops_unroll_into_one_certificate() {
    let source = r#"
fn add(a, b i64) i64 { a + b }
fn fold(x i64) i64 {
    mut v = x;
    for i in 1..4 { v = bit_xor(v, i); }
    v
}
fn pick(x i64, flip bool) i64 { if flip { -x } else { x } }
fn main() i64 { add(fold(20), pick(22, true)) }
"#;
    let (temp, exports) = export_all(source);
    assert_eq!(certified(&exports).len(), 4, "{exports:?}");
    check_all(&temp, &exports);
}

#[test]
fn unguarded_division_fails_closed_without_a_certificate() {
    let source = "fn f(x, y i64) i64 { x / y }";
    let (temp, exports) = export_all(source);
    let skipped = unsupported(&exports);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].function, "f");
    assert!(
        skipped[0].result.as_ref().unwrap_err().contains("division"),
        "{:?}",
        skipped[0].result
    );
    assert!(fs::read_dir(&temp.0).unwrap().next().is_none());
}

#[test]
fn unsupported_constructs_fail_closed_without_certificates() {
    for source in [
        "fn f(x f64) f64 { x + 1.0 }",
        "fn f(n i64) i64 { while true {} 0 }",
        "fn f(x i64) i64 { f(x) }",
        "fn f(n i64) i64 { mut v = 0; for i in 0..n { v += i * i; } v }",
        "fn main() i64 !io { write_byte(65) }",
    ] {
        let (temp, exports) = export_all(source);
        assert!(certified(&exports).is_empty(), "{source}: {exports:?}");
        assert!(fs::read_dir(&temp.0).unwrap().next().is_none());
    }
}

#[test]
fn cli_cert_flag_reports_certificates_and_writes_files() {
    let temp = Temp::new("cli");
    let source = GUARDED_DIVISION;
    let file = temp.0.join("input.sg");
    fs::write(&file, source).unwrap();
    let dir = temp.0.join("certs");
    let out = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .args([
            "v2",
            "verify",
            file.to_str().unwrap(),
            "--json",
            "--cert",
            dir.to_str().unwrap(),
        ])
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "{text} {:?}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        text.contains(r#""certificates":[{"function":"safe","status":"certified""#),
        "{text}"
    );
    let cert = dir.join("safe.lean");
    assert!(cert.is_file());
    let body = fs::read_to_string(&cert).unwrap();
    assert!(body.contains("import Sang.VCGen"));
    assert!(body.contains("#audit_axioms safe_cond"));
    assert!(!body.contains("sorry"));
}
