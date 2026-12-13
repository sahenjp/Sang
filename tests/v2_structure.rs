use sangc::v2::edit::revision;
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn cli(source: &str, command: &str, args: &[&str]) -> Output {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "sang-v2-structure-{}-{}.sg",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .args(["v2", command])
        .arg(&path)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), source);
    fs::remove_file(path).unwrap();
    output
}

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn patch_keeps_negative_eval_separate() {
    for gap in ["\n", " // 保持🍎\r\n    "] {
        let source = format!("fn main() i64 {{ let a = 1{gap}2\na }}");
        let preview = success(cli(
            &source,
            "patch",
            &["main:eval0", &revision(&source), "-7"],
        ));
        assert_eq!(preview, format!("fn main() i64 {{ let a = 1;{gap}-7\na }}"));
        assert_eq!(success(cli(&preview, "run", &[])), "1\n");
    }
}

#[test]
fn patch_does_not_turn_adjacent_expressions_into_calls() {
    for (source, id, replacement) in [
        ("fn main() i64 { let x=1; x\n2\nx }", "main:eval1", "(2)"),
        ("fn main() i64 { let x=1; 2\n(2)\nx }", "main:eval0", "x"),
    ] {
        let preview = success(cli(source, "patch", &[id, &revision(source), replacement]));
        assert_eq!(preview, "fn main() i64 { let x=1; x;\n(2)\nx }");
    }
}

#[test]
fn patch_rejects_a_compilable_candidate_that_loses_the_target() {
    // Lowering folds the minimum signed integer to a single literal.
    let source = "fn main() i64 { -1 }";
    let output = cli(
        source,
        "patch",
        &["main:tail.x", &revision(source), "9223372036854775808"],
    );
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("main:tail.x"));
}

#[test]
fn fmt_loop_separator_is_stable() {
    for gap in ["; ", "; // 反復\n", " # 末尾\n; "] {
        let source = format!("fn main() i64 {{ for i in 0..2 {{}}{gap}3 }}");
        let first = success(cli(&source, "fmt", &[]));
        assert!(first.contains("\n    3\n"), "{first}");
        let comment = gap.trim_matches([';', ' ', '\n']);
        if !comment.is_empty() {
            assert_eq!(first.matches(comment).count(), 1);
        }
        assert_eq!(success(cli(&first, "fmt", &[])), first);
        assert_eq!(success(cli(&first, "run", &[])), "3\n");
    }
}

#[test]
fn fmt_keeps_a_trailing_comment_on_a_braced_statement() {
    let source = "fn main() i64 { let x=if 1<2 {1}else{2}; // 値\nx }";
    let first = success(cli(source, "fmt", &[]));
    assert!(first.contains("}; // 値\n"), "{first}");
    assert_eq!(success(cli(&first, "fmt", &[])), first);
}

#[test]
fn fmt_rejects_growth_past_input_limit_before_printing() {
    let mut source = String::from("fn main()i64{1}#🍏");
    source.push_str(&"a".repeat(1024 * 1024 - source.len()));
    success(cli(&source, "check", &[]));
    let out = cli(&source, "fmt", &[]);
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("1 MiB"));
}
