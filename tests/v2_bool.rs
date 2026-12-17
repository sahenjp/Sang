use sangc::v2::cli::analyze;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "sang-bool-{}-{}",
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

impl Drop for Temp {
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

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// `check`, `run` and `build` must agree that `bool` is a first-class type and
/// that both backends print the same result.
fn both(source: &str, expected: &str) {
    let dir = Temp::new();
    fs::write(dir.join("main.sg"), source).unwrap();
    assert_eq!(success(cli(&dir.0, &["check", "main.sg"])), "");
    assert_eq!(success(cli(&dir.0, &["run", "main.sg"])), expected);
    success(cli(&dir.0, &["build", "main.sg", "-o", "program"]));
    let out = Command::new(dir.join("program")).output().unwrap();
    assert_eq!(success(out), expected);
}

fn rejected(source: &str) -> String {
    analyze(source)
        .err()
        .expect("invalid program accepted")
        .message
}

#[test]
fn bool_return_type_works_in_both_backends() {
    both(
        r#"fn yes() bool { true }
fn no() bool { false }
fn main() i64 {
    if yes() { if no() { 0 } else { 1 } } else { 2 }
}
"#,
        "1\n",
    );
}

#[test]
fn bool_is_first_class_in_params_bindings_structs_and_enums() {
    both(
        r#"struct Flags {
    on bool,
    count i64,
}

enum Maybe {
    None,
    Some(bool),
}

fn yes() bool { true }
fn flip(value bool) bool { if value { false } else { true } }
fn pick(flag bool, a, b i64) i64 { if flag { a } else { b } }

fn main() i64 {
    let flag = yes();
    mut toggled = flip(flag);
    toggled = flip(toggled);
    let flags = Flags { on: toggled, count: 3 };
    let maybe = Maybe::Some(flags.on);
    let unwrapped = match maybe {
        Maybe::None => false,
        Maybe::Some(inner) => inner,
    }
    if flag == unwrapped { pick(flags.on, flags.count, 0) } else { 0 }
}
"#,
        "3\n",
    );
}

#[test]
fn bool_locals_survive_loops_and_reassignment() {
    both(
        r#"fn main() i64 {
    mut seen = false;
    mut hits = 0;
    for i in 0..5 {
        if i == 3 { seen = true; } else { }
        if seen { hits = hits + 1; } else { }
    }
    if seen { hits } else { 0 }
}
"#,
        "2\n",
    );
}

#[test]
fn bool_is_rejected_where_a_value_is_expected() {
    for (source, message) in [
        ("fn main() bool { true }\n", "main must return i64"),
        ("fn main() i64 { let true = 1; 0 }\n", "expected identifier"),
        (
            "fn main() i64 { let false = 1; 0 }\n",
            "expected identifier",
        ),
        (
            "fn takes(flag bool) i64 { flag }\nfn main() i64 { 0 }\n",
            "takes returns i64, got bool",
        ),
        (
            "fn main() i64 { write_byte(true) }\n",
            "write_byte expects i64",
        ),
        (
            "fn main() i64 { if 1 { 1 } else { 0 } }\n",
            "if condition expects bool",
        ),
        (
            "fn main() i64 { true + 1 }\n",
            "operands differ: bool and i64",
        ),
    ] {
        let error = rejected(source);
        assert!(error.contains(message), "{source}: {error}");
    }
}

#[test]
fn logical_operators_skip_traps_and_evaluate_effects_once_in_order() {
    both(
        r#"fn mark(n i64, result bool) bool !io {
    write_byte(n)
    result
}
fn guarded(x i64) bool {
    x != 0 && 10 / x > 1 || x == 0 && !(false && 1 / x == 0)
}
fn main() i64 !io {
    let a = mark(65, true) || mark(88, false)
    let b = mark(66, false) && mark(89, true)
    let c = mark(67, false) || mark(68, true) && mark(69, true)
    if a && !b && !!c && guarded(0) && guarded(2) && !guarded(12) {
        println("!")
    } else { exit(1) }
}"#,
        "ABCDE!\n",
    );
}

#[test]
fn logical_types_and_effects_are_checked_even_on_skipped_branches() {
    for (expr, expected) in [
        ("!1", "expects bool"),
        ("1 && 2", "expects bool"),
        ("1.0 || 2.0", "expects bool"),
        ("false && 2", "operands differ"),
        ("true || println(\"bad\") == 0", "!io"),
        ("true || unknown", "unknown"),
    ] {
        let error = rejected(&format!(
            "fn main() i64 {{ if {expr} {{ 1 }} else {{ 0 }} }}"
        ));
        assert!(error.contains(expected), "{expr}: {error}");
    }
}

#[test]
fn logical_format_and_patch_preserve_lambdas_effects_and_precedence() {
    let dir = Temp::new();
    let path = dir.join("logic.sg");
    fs::write(
        &path,
        r#"fn ok(a,b bool) bool{a&&!b}
fn main() i64 !io {
    let test = || !!true||false&&false
    if !ok(false,true)&&test(){println("ok")}else{exit(2)}
}"#,
    )
    .unwrap();
    let formatted = success(cli(&dir.0, &["fmt", "logic.sg"]));
    for expected in [
        "a && !b",
        "i64 !io",
        "|| !!true || false && false",
        "if !ok(false, true) && test()",
    ] {
        assert!(formatted.contains(expected), "{formatted}");
    }
    fs::write(&path, &formatted).unwrap();
    assert_eq!(success(cli(&dir.0, &["fmt", "logic.sg"])), formatted);
    assert_eq!(success(cli(&dir.0, &["run", "logic.sg"])), "ok\n");
    let info = success(cli(&dir.0, &["inspect", "logic.sg", "--fn", "ok"]));
    let rev = info.split_whitespace().nth(1).unwrap();
    for (id, expected) in [
        ("ok:tail.l", "(a || b) && !b"),
        ("ok:tail.r.x", "a && !(a || b)"),
    ] {
        let patch = success(cli(&dir.0, &["patch", "logic.sg", id, rev, "a || b"]));
        assert!(patch.contains(expected), "{patch}");
    }
}
