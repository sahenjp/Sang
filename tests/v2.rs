use sangc::v2::{edit, syntax};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);
impl Source {
    fn new(source: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "sang-v2-test-{}-{}.sg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }
    fn cli(&self, args: &[&str]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sangc"));
        command.arg("v2");
        for arg in args {
            if *arg == "FILE" {
                command.arg(&self.0);
            } else {
                command.arg(arg);
            }
        }
        command.output().unwrap()
    }
    fn inspect(&self) -> String {
        let out = self.cli(&["inspect", "FILE"]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    }
    fn revision(&self) -> String {
        self.inspect()
            .lines()
            .find_map(|line| line.strip_prefix("revision: "))
            .unwrap()
            .to_owned()
    }
}
impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run_source(source: &str) -> Output {
    Source::new(source).cli(&["run", "FILE"])
}

#[test]
fn answer_runs_42_through_cranelift() {
    let src = Source::new(include_str!("../examples/v2/answer.sg"));
    let out = src.cli(&["run", "FILE"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"42\n");
}

#[test]
fn recursion_lets_and_if_expression_execute() {
    let out = run_source(
        r#"fn fib(n i64) i64 {
  if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}
fn pick(x i64) i64 {
  let big = if x > 5 { let y = x * 2; y } else { x + 1 };
  big
}
fn main() i64 {
  let a = fib(10);
  a + pick(6) - pick(2)
}
"#,
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"64\n");
}

#[test]
fn cst_is_lossless_and_has_spans_and_comments() {
    let source = "// lead\nfn main() i64 { 1 + 2 } # tail\n";
    let parsed = syntax::parse(source).unwrap();
    assert_eq!(parsed.cst.source_text(), source);
    assert_eq!(parsed.cst.root.span.start, 0);
    assert_eq!(parsed.cst.root.span.end, source.len());
    assert!(
        parsed
            .cst
            .tokens
            .iter()
            .any(|token| token.kind == sangc::v2::token::TokenKind::Comment
                && token.text == "// lead")
    );

    fn find<'a>(
        node: &'a sangc::v2::syntax::CstNode,
        kind: sangc::v2::syntax::NodeKind,
    ) -> Option<&'a sangc::v2::syntax::CstNode> {
        if node.kind == kind {
            return Some(node);
        }
        node.children.iter().find_map(|child| match child {
            sangc::v2::syntax::CstElement::Node(node) => find(node, kind),
            sangc::v2::syntax::CstElement::Token(_) => None,
        })
    }
    let binary = find(&parsed.cst.root, sangc::v2::syntax::NodeKind::BinaryExpr).unwrap();
    let start = source.find("1 + 2").unwrap();
    assert_eq!(binary.span, start..start + "1 + 2".len());
}

#[test]
fn inspect_ids_are_deterministic_across_trivia_changes() {
    let compact =
        syntax::parse("fn add(a, b i64) i64 { a + b }\nfn main() i64 { add(20, 22) }").unwrap();
    let spacious = syntax::parse(
        "// c\nfn add(a, b i64) i64 {\n  # x\n  a + b // z\n}\n\nfn main() i64 {\n  add(20, 22)\n}",
    )
    .unwrap();
    let compact_hir = sangc::v2::hir::lower(&compact.program).unwrap();
    let spacious_hir = sangc::v2::hir::lower(&spacious.program).unwrap();
    let compact_ids: Vec<_> = edit::expressions(&compact_hir, "")
        .into_iter()
        .map(|expr| expr.qualified_id)
        .collect();
    let spacious_ids: Vec<_> = edit::expressions(&spacious_hir, "")
        .into_iter()
        .map(|expr| expr.qualified_id)
        .collect();
    assert_eq!(compact_ids, spacious_ids);
    assert!(compact_ids.contains(&"add:tail".to_owned()));
    assert!(compact_ids.contains(&"main:tail.arg1".to_owned()));
}

#[test]
fn formatter_is_canonical_idempotent_and_keeps_comments() {
    let src = Source::new(
        "// lead\nfn add(a, b i64) i64 { # inner\n a+b // tail\n}\nfn main() i64 { add(20,22) }",
    );
    let first = src.cli(&["fmt", "FILE"]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let formatted = String::from_utf8(first.stdout).unwrap();
    assert!(formatted.contains("// lead"));
    assert!(formatted.contains("# inner"));
    assert!(formatted.contains("// tail"));
    assert!(formatted.contains("a + b"));
    assert!(formatted.contains("add(20, 22)"));
    let again = Source::new(&formatted);
    let second = again.cli(&["fmt", "FILE"]);
    assert!(second.status.success());
    assert_eq!(second.stdout, formatted.as_bytes());
    let check = again.cli(&["check", "FILE"]);
    assert!(
        check.status.success(),
        "{}",
        String::from_utf8_lossy(&check.stderr)
    );

    let lets = Source::new("fn main() i64 { let x = 1\nlet y = 2; x + y; }");
    let formatted = lets.cli(&["fmt", "FILE"]);
    assert!(formatted.status.success());
    assert_eq!(
        String::from_utf8(formatted.stdout).unwrap(),
        "fn main() i64 {\n    let x = 1;\n    let y = 2;\n    x + y\n}\n"
    );
}

#[test]
fn patch_outputs_validated_preview_and_retains_trivia() {
    let original =
        "// keep\nfn add(a, b i64) i64 { a + b } # tail\n\nfn main() i64 { add(20, 22) }\n";
    let src = Source::new(original);
    let rev = src.revision();
    let out = src.cli(&["patch", "FILE", "add:tail", &rev, "a * b"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let preview = String::from_utf8(out.stdout).unwrap();
    assert!(preview.contains("// keep"));
    assert!(preview.contains("# tail"));
    assert!(preview.contains("a * b"));
    assert_eq!(src_read(&src), original, "patch must not mutate the input");
    let patched = Source::new(&preview);
    let run = patched.cli(&["run", "FILE"]);
    assert_eq!(run.stdout, b"440\n");
}

fn src_read(src: &Source) -> String {
    fs::read_to_string(&src.0).unwrap()
}

#[test]
fn patch_rejects_stale_injection_type_errors_and_bad_ids() {
    let src = Source::new(include_str!("../examples/v2/answer.sg"));
    let rev = src.revision();
    for (id, revision, replacement) in [
        ("add:tail", "0000000000000000", "a * b"),
        ("add:tail", rev.as_str(), "1 } fn evil() i64 { 0 }"),
        ("add:tail", rev.as_str(), "a < b"),
        ("add:tail", rev.as_str(), "missing"),
        ("bad", rev.as_str(), "1"),
        ("main:tail.arg0", rev.as_str(), "1 2"),
    ] {
        let out = src.cli(&["patch", "FILE", id, revision, replacement]);
        assert!(
            !out.status.success(),
            "{id} {replacement} unexpectedly succeeded"
        );
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn rejects_invalid_types_duplicates_and_malformed_input() {
    for source in [
        "fn main() i32 { 1 }",
        "fn main() i64 { 1 }\nfn main() i64 { 2 }",
        "fn f(a, a i64) i64 { a }\nfn main() i64 { f(1, 2) }",
        "fn main() i64 { let x = 1; let x = 2; x }",
        "fn main() i64 { missing }",
        "fn main() i64 { 1 + (1 < 2) }",
        "fn main() i64 { if 1 { 1 } else { 2 } }",
        "fn main() i64 { if 1 < 2 { 1 } }",
        "fn main() i64 { 1",
        "fn main() i64 { 1 } @",
    ] {
        let src = Source::new(source);
        let out = src.cli(&["check", "FILE"]);
        assert!(!out.status.success(), "unexpected success: {source}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}

#[test]
fn oversized_input_is_rejected_instead_of_overflowing() {
    let source = format!("fn main() i64 {{ 1{} }}", "+1".repeat(900));
    let src = Source::new(&source);
    let out = src.cli(&["check", "FILE"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("token limit"), "{stderr}");
    assert!(!stderr.contains("overflowed its stack"));
}

#[test]
fn division_errors_are_runtime_diagnostics_not_crashes() {
    for (source, message) in [
        ("fn main() i64 { 1 / 0 }", "division by zero"),
        ("fn main() i64 { 1 % 0 }", "division by zero"),
        (
            "fn main() i64 { -9223372036854775808 / -1 }",
            "integer division overflow",
        ),
    ] {
        let out = run_source(source);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(message), "{stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}
