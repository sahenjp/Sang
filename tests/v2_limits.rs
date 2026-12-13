use sangc::v2::syntax;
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
            "sang-v2-limits-test-{}-{}.sg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }

    fn cli(&self, args: &[&str]) -> Output {
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg("ulimit -c 0; exec \"$@\"")
            .arg("sang-v2-limits-test")
            .arg(env!("CARGO_BIN_EXE_sangc"))
            .arg("v2");
        for arg in args {
            if *arg == "FILE" {
                command.arg(&self.0);
            } else {
                command.arg(arg);
            }
        }
        command.output().unwrap()
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn program(expr: String) -> String {
    format!("fn main() i64 {{ {expr} }}\n")
}

fn check_source(source: &str) -> Output {
    Source::new(source).cli(&["check", "FILE"])
}

fn assert_no_crash(out: &Output) {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.code().is_some(),
        "child terminated by signal: {stderr}"
    );
    for needle in [
        "overflowed its stack",
        "fatal runtime error",
        "core dumped",
        "panicked",
        "segmentation fault",
    ] {
        assert!(!stderr.contains(needle), "{stderr}");
    }
}

fn assert_check_success(out: Output) {
    assert_no_crash(&out);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(out.stdout.is_empty());
}

fn assert_depth_error(out: Output) {
    assert_no_crash(&out);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(out.stdout.is_empty());
    assert!(
        stderr.contains("expression nesting exceeds 256 levels"),
        "{stderr}"
    );
}

#[test]
fn nested_parentheses_at_limit_are_accepted_in_child_process() {
    let expr = format!("{}1{}", "(".repeat(256), ")".repeat(256));
    assert_check_success(check_source(&program(expr)));
}

#[test]
fn nested_parentheses_over_limit_are_rejected_cleanly_in_child_process() {
    let expr = format!("{}1{}", "(".repeat(257), ")".repeat(257));
    assert_depth_error(check_source(&program(expr)));
}

#[test]
fn unary_chain_at_limit_is_accepted_in_child_process() {
    let expr = format!("{}1", "-".repeat(256));
    assert_check_success(check_source(&program(expr)));
}

#[test]
fn unary_chain_over_limit_is_rejected_cleanly_in_child_process() {
    let expr = format!("{}1", "-".repeat(257));
    assert_depth_error(check_source(&program(expr)));
}

#[test]
fn mixed_unary_parentheses_at_limit_are_accepted_in_child_process() {
    let expr = format!("{}1{}", "(-".repeat(128), ")".repeat(128));
    assert_check_success(check_source(&program(expr)));
}

#[test]
fn mixed_unary_parentheses_over_limit_are_rejected_cleanly_in_child_process() {
    let expr = format!("{}1{}", "(-".repeat(129), ")".repeat(129));
    assert_depth_error(check_source(&program(expr)));
}

fn mixed_expression(layers: usize) -> String {
    let mut expr = "1".to_owned();
    for index in 0..layers {
        expr = match index % 4 {
            0 => format!("(-({expr}))"),
            1 => format!("(1 + {expr})"),
            2 => format!("id({expr})"),
            _ => format!("if 1 == 1 {{ {expr} }} else {{ 0 }}"),
        };
    }
    expr
}

#[test]
fn mixed_call_binary_if_and_unary_nesting_is_stack_safe_in_child_process() {
    let expr = mixed_expression(64);
    let source = format!("fn id(x i64) i64 {{ x }}\n{}", program(expr));
    assert_check_success(check_source(&source));
}

#[test]
fn parse_expression_rejects_30000_terms_by_token_limit_before_parser_events() {
    let replacement = vec!["1"; 30_000].join("+");
    assert!(replacement.len() < 64 * 1024);
    let error = syntax::parse_expression(&replacement).unwrap_err();
    assert_eq!(
        error.message,
        "replacement expression exceeds 1024 token limit"
    );
}

#[test]
fn parse_expression_keeps_64_kib_byte_cap() {
    let replacement = "1".repeat(64 * 1024 + 1);
    let error = syntax::parse_expression(&replacement).unwrap_err();
    assert_eq!(error.message, "replacement expression exceeds 64 KiB limit");
}

#[test]
fn large_30000_term_patch_is_rejected_before_candidate_cst_work() {
    let src = Source::new("fn main() i64 { 1 }\n");
    let inspect = src.cli(&["inspect", "FILE"]);
    assert_no_crash(&inspect);
    assert_eq!(inspect.status.code(), Some(0));
    let stdout = String::from_utf8(inspect.stdout).unwrap();
    let revision = stdout
        .lines()
        .find_map(|line| line.strip_prefix("revision: "))
        .unwrap();
    let replacement = vec!["1"; 30_000].join("+");
    assert!(replacement.len() < 64 * 1024);

    let out = src.cli(&["patch", "FILE", "main:tail", revision, replacement.as_str()]);
    assert_no_crash(&out);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(out.stdout.is_empty());
    assert!(
        stderr.contains("replacement expression exceeds 1024 token limit"),
        "{stderr}"
    );
}
