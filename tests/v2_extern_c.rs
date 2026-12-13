use sangc::v2::{cli::analyze, format, jit};
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn both(source: &str, expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-extern-{}-{}",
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
    assert_eq!(success(cli(&["check", "main.sg"])), "");
    assert_eq!(success(cli(&["run", "main.sg"])), expected);
    success(cli(&["build", "main.sg", "-o", "program"]));
    let out = Command::new(dir.join("program")).output().unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(success(out), expected);
}

#[test]
fn labs_example() {
    both(include_str!("../examples/v2/extern_c.sg"), "42\n");
}

#[cfg(unix)]
#[test]
fn zero_argument_system_call_and_unused_declaration() {
    both(
        r#"
extern "C" fn getpid() i32
extern "C" fn sang_test_unused_symbol() i64
fn main() i64 { if getpid() > 0 { 1 } else { 0 } }
"#,
        "1\n",
    );
}

#[test]
fn forward_declarations_and_native_widths() {
    both(
        r#"
fn main() i64 { helper(-38) + strlen("🍎") }
fn helper(x i64) i64 { labs(abs(x)) }
extern "C" fn abs(x i32) i32
extern "C" fn labs(x i64) i64
extern "C" fn strlen(s cstr) i64
"#,
        "42\n",
    );
}

#[test]
fn c_strings_and_signed_results() {
    both(
        r#"
extern "C" fn strcmp(a, b cstr) i32
extern "C" fn strlen(s cstr) i64
fn main() i64 {
    let s = "a#//b"
    if strcmp(s, "z") < 0 { strlen(s) + strlen("") } else { 0 }
}
"#,
        "5\n",
    );
}

#[test]
fn extern_syntax_is_lossless_and_formatting_is_stable() {
    let source = "extern \"C\" fn strlen(s cstr)i64; // bytes\nfn main() i64{strlen(\"abc\")}";
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    let formatted = format::format(&analysis.parsed);
    assert!(formatted.contains("i64 // bytes\nfn main()"), "{formatted}");
    assert_eq!(
        format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
    let example = analyze(include_str!("../examples/v2/extern_c.sg")).unwrap();
    assert!(format::format(&example.parsed).contains("i64\nfn main()"));
}

#[test]
fn invalid_calls_are_type_errors() {
    for (call, error) in [
        ("labs()", "labs expects 1 arguments, got 0"),
        ("labs(1, 2)", "labs expects 1 arguments, got 2"),
        ("labs(1 < 2)", "labs argument 1 expects i64, got bool"),
        ("labs(b)", "labs argument 1 expects i64, got i64 buffer"),
        ("strlen(0)", "strlen argument 1 expects cstr, got i64"),
        ("strlen(\"a\0b\")", "cstr cannot contain NUL"),
    ] {
        let source = format!(
            r#"
extern "C" fn labs(x i64) i64
extern "C" fn strlen(s cstr) i64
fn main() i64 {{ let b = buffer(1, 0); {call} }}
"#
        );
        let err = analyze(&source).err().expect("invalid call accepted");
        assert!(err.message.contains(error), "{err}");
        assert!(err.span.is_some());
    }
}

#[test]
fn rejects_duplicate_or_invalid_declarations() {
    for (decl, error) in [
        (
            r#"extern "C" fn labs(a i64) i64"#,
            "duplicate function labs",
        ),
        ("fn labs(a i64) i64 { a }", "duplicate function labs"),
        (r#"extern "C" fn main() i64"#, "main cannot be extern"),
        (r#"extern "C" fn len(a i64) i64"#, "collides with a builtin"),
        (r#"extern "C" fn f(x, x i64) i64"#, "duplicate binding x"),
        (r#"extern "C" fn f(x [i64]) i64"#, "extern C type"),
        (r#"extern "C" fn f() cstr"#, "extern C result"),
        (r#"extern "C" fn f() i64 { 1 }"#, "cannot have a body"),
        (r#"extern "Rust" fn f() i64"#, "only the C ABI"),
    ] {
        let source = format!("extern \"C\" fn labs(x i64) i64\n{decl}\nfn main() i64 {{ 0 }}");
        let err = analyze(&source)
            .err()
            .expect("invalid declaration accepted");
        assert!(err.message.contains(error), "{err}");
    }
}

#[test]
fn missing_symbol_is_a_link_diagnostic() {
    let analysis = analyze(
        r#"
extern "C" fn sang_test_no_such_symbol() i64
fn main() i64 { sang_test_no_such_symbol() }
"#,
    )
    .unwrap();
    let error = jit::compile_check(&analysis.mir).unwrap_err();
    assert!(error
        .message
        .contains("unresolved extern C symbol sang_test_no_such_symbol"));
}

#[test]
fn missing_symbol_is_rejected_identically_by_check_run_and_build() {
    assert_missing_symbol(
        "fn unreachable_caller() i64 { sang_test_no_such_symbol_xyz() }\nfn main() i64 { 7 }",
    );
}

#[test]
fn folding_a_dead_branch_does_not_hide_a_missing_symbol() {
    assert_missing_symbol(
        "fn main() i64 { if false { sang_test_no_such_symbol_xyz() } else { 42 } }",
    );
}

fn assert_missing_symbol(functions: &str) {
    let source = format!("extern \"C\" fn sang_test_no_such_symbol_xyz() i64\n{functions}\n");
    let analysis = analyze(&source).unwrap();
    let error = jit::compile_check(&analysis.mir).unwrap_err();
    assert_eq!(
        error.message,
        "unresolved extern C symbol sang_test_no_such_symbol_xyz"
    );
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-extern-consistency-{}-{}",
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
    let expected = "main.sg: unresolved extern C symbol sang_test_no_such_symbol_xyz\n";
    for args in [
        vec!["check", "main.sg"],
        vec!["run", "main.sg"],
        vec!["build", "main.sg", "-o", "program"],
    ] {
        let out = cli(&args);
        assert_eq!(out.status.code(), Some(1), "{args:?} accepted the program");
        assert_eq!(String::from_utf8_lossy(&out.stderr), expected, "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
    }
    assert!(!dir.join("program").exists());
    fs::remove_dir_all(dir).unwrap();
}
