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
            "sang-v2-edit-test-{}-{}.sg",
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

    fn revision(&self) -> String {
        let out = self.cli(&["inspect", "FILE"]);
        assert_success(&out);
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix("revision: "))
            .unwrap()
            .to_owned()
    }

    fn patch(&self, id: &str, replacement: &str) -> String {
        let revision = self.revision();
        let out = self.cli(&["patch", "FILE", id, &revision, replacement]);
        assert_success(&out);
        String::from_utf8(out.stdout).unwrap()
    }

    fn fmt(&self) -> String {
        let out = self.cli(&["fmt", "FILE"]);
        assert_success(&out);
        String::from_utf8(out.stdout).unwrap()
    }

    fn check(&self) {
        assert_success(&self.cli(&["check", "FILE"]));
    }

    fn run_stdout(&self) -> Vec<u8> {
        let out = self.cli(&["run", "FILE"]);
        assert_success(&out);
        out.stdout
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "status {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn patch_preserves_binary_operand_precedence() {
    for (source, replacement, expected_text, expected_value) in [
        ("fn main() i64 { 2 * 3 }", "4 + 5", "2 * (4 + 5)", "18\n"),
        ("fn main() i64 { 12 / 3 }", "2 * 3", "12 / (2 * 3)", "2\n"),
    ] {
        let src = Source::new(source);
        let preview = src.patch("main:tail.r", replacement);
        assert!(preview.contains(expected_text), "{preview}");
        assert_eq!(fs::read_to_string(&src.0).unwrap(), source);
        let patched = Source::new(&preview);
        assert_eq!(patched.run_stdout(), expected_value.as_bytes());
    }
}

#[test]
fn patch_preserves_unary_and_nested_operand_trees() {
    let unary = Source::new("fn main() i64 { -2 }");
    let preview = unary.patch("main:tail.x", "1 + 2");
    assert!(preview.contains("-(1 + 2)"), "{preview}");
    assert_eq!(Source::new(&preview).run_stdout(), b"-3\n");

    let nested = Source::new("fn main() i64 { 12 / (2 + 2) }");
    let preview = nested.patch("main:tail.r", "2 * 3");
    assert!(preview.contains("12 / (2 * 3)"), "{preview}");
    assert_eq!(Source::new(&preview).run_stdout(), b"2\n");
}

#[test]
fn complete_tail_patch_is_not_wrapped_and_retains_surrounding_trivia() {
    let original = "// keep\nfn main() i64 { 2 * 3 } # tail\n";
    let src = Source::new(original);
    let preview = src.patch("main:tail", "4 + 5");
    assert_eq!(preview, "// keep\nfn main() i64 { 4 + 5 } # tail\n");
    assert_eq!(fs::read_to_string(&src.0).unwrap(), original);
}

#[test]
fn patch_separates_replacement_from_lexical_neighbors() {
    let src = Source::new("fn main()i64{let x=1<2;if(x){1}else{2}}");
    let preview = src.patch("main:tail.cond", "x");
    assert_eq!(preview, "fn main()i64{let x=1<2;if x{1}else{2}}");
    assert_eq!(Source::new(&preview).run_stdout(), b"1\n");
}

#[test]
fn formatter_output_for_113_lets_is_reparseable_and_idempotent() {
    let mut source = String::from("fn main()i64{");
    for index in 0..113 {
        source.push_str(&format!("let a{index}=1\n"));
    }
    source.push_str("42}");

    let src = Source::new(&source);
    let formatted = src.fmt();
    assert_eq!(
        formatted
            .lines()
            .filter(|line| line.starts_with("    let a"))
            .count(),
        113,
        "{formatted}"
    );

    let reparsed = Source::new(&formatted);
    reparsed.check();
    assert_eq!(reparsed.fmt(), formatted);
    assert_eq!(reparsed.run_stdout(), b"42\n");
}

#[test]
fn formatter_normalizes_semicolon_after_trailing_comment() {
    let src = Source::new("fn main()i64{let x=1 // lhs\n; x}");
    let formatted = src.fmt();
    assert!(formatted.contains("let x = 1; // lhs"), "{formatted}");
    assert!(
        !formatted.lines().any(|line| line.trim() == ";"),
        "{formatted}"
    );

    let reparsed = Source::new(&formatted);
    reparsed.check();
    assert_eq!(reparsed.fmt(), formatted);
    assert_eq!(reparsed.run_stdout(), b"1\n");
}

#[test]
fn trivia_does_not_count_against_the_token_limit() {
    let trivia = "\n// padding\n".repeat(500);
    let source = format!("{trivia}fn main()i64{{42}}{trivia}");
    let src = Source::new(&source);
    src.check();
}
