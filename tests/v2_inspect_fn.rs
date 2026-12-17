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
            "sang-v2-inspect-fn-{}-{}.sg",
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

fn assert_failure(out: &Output) -> String {
    assert!(!out.status.success(), "expected failure, got success");
    String::from_utf8_lossy(&out.stderr).to_string()
}

fn stdout(out: Output) -> String {
    assert_success(&out);
    String::from_utf8(out.stdout).unwrap()
}

const SOURCE: &str = "fn foo(x i64) i64 { x + 1 }\nfn fool(x i64) i64 { x + 100 }\nfn main() i64 { foo(40) + fool(0) }\n";

#[test]
fn fn_filter_preserves_exact_ids_and_excludes_prefixed_functions() {
    let src = Source::new(SOURCE);
    let full = stdout(src.cli(&["inspect", "FILE"]));
    let filtered = stdout(src.cli(&["inspect", "FILE", "--fn", "foo"]));

    assert_eq!(filtered.lines().next(), full.lines().next());
    assert!(filtered.contains("item foo kind=fn span="), "{filtered}");
    assert!(filtered.contains("body foo:body span="), "{filtered}");
    assert!(
        filtered.lines().any(|line| line.starts_with("expr foo:")),
        "{filtered}"
    );
    for line in filtered.lines().skip(1) {
        assert!(
            full.lines().any(|full| full == line),
            "{line} not in {full}"
        );
        assert!(
            line.starts_with("item foo ")
                || line.starts_with("body foo:body ")
                || line.starts_with("expr foo:"),
            "unexpected line: {line}"
        );
    }
    for forbidden in [
        "item fool ",
        "body fool:body ",
        "expr fool:",
        "item main ",
        "body main:body ",
        "expr main:",
    ] {
        assert!(!filtered.contains(forbidden), "{filtered}");
    }
}

#[test]
fn returned_ids_patch_roundtrip_then_stale_revision_is_rejected() {
    let src = Source::new(SOURCE);
    let filtered = stdout(src.cli(&["inspect", "FILE", "--fn", "foo"]));
    let revision = filtered
        .lines()
        .find_map(|line| line.strip_prefix("revision: "))
        .unwrap()
        .to_owned();
    let id = filtered
        .lines()
        .find_map(|line| line.strip_prefix("expr ")?.split_whitespace().next())
        .unwrap();
    assert_eq!(id, "foo:tail");

    let patched = stdout(src.cli(&["patch", "--write", "FILE", id, &revision, "x + 2"]));
    assert!(patched.contains("fn foo(x i64) i64 { x + 2 }"), "{patched}");
    assert_eq!(fs::read_to_string(&src.0).unwrap(), patched);
    let run = src.cli(&["run", "FILE"]);
    assert_success(&run);
    assert_eq!(run.stdout, b"142\n");
    let reinspected = stdout(src.cli(&["inspect", "FILE", "--fn", "foo"]));
    assert_ne!(
        reinspected
            .lines()
            .find_map(|line| line.strip_prefix("revision: "))
            .unwrap(),
        revision
    );
    assert!(
        reinspected.contains("expr foo:tail type=i64 kind=binary"),
        "{reinspected}"
    );
    assert!(reinspected.contains("text=x + 2"), "{reinspected}");

    let stale = src.cli(&["patch", "--write", "FILE", id, &revision, "x + 3"]);
    let stderr = assert_failure(&stale);
    assert!(stderr.contains("stale revision"), "{stderr}");
    assert_eq!(fs::read_to_string(&src.0).unwrap(), patched);
}

#[test]
fn includes_specialized_and_lifted_expressions_by_source_location() {
    let src = Source::new(include_str!("../examples/v2/higher_order.sg"));
    let apply = stdout(src.cli(&["inspect", "FILE", "--fn", "apply"]));
    assert!(apply.contains("expr apply$i64:tail "), "{apply}");
    assert!(!apply.contains("expr main:"));
    let main = stdout(src.cli(&["inspect", "FILE", "--fn", "main"]));
    assert!(main.contains("expr $lambda2:tail.r "), "{main}");
    assert!(!main.contains("expr apply$i64:"));
    let rev = main
        .lines()
        .next()
        .unwrap()
        .strip_prefix("revision: ")
        .unwrap();
    let patched = stdout(src.cli(&["patch", "FILE", "$lambda2:tail.r", rev, "3"]));
    assert!(patched.contains("x * 3"));

    let effects = Source::new(include_str!("../bench/v2/dynamic/effects.sg"));
    let main = stdout(effects.cli(&["inspect", "FILE", "--fn", "main"]));
    assert!(main.contains("text=resume(total)"));
    assert!(!main.contains("span=0..0 "));
    assert!(!main.contains("expr step:"));
}

#[test]
fn unknown_function_and_malformed_fn_arguments_are_rejected() {
    let src = Source::new(SOURCE);
    let unknown = src.cli(&["inspect", "FILE", "--fn", "fo"]);
    let stderr = assert_failure(&unknown);
    assert!(stderr.contains("unknown function: fo"), "{stderr}");
    assert!(unknown.stdout.is_empty());

    let empty = src.cli(&["inspect", "FILE", "--fn", ""]);
    let stderr = assert_failure(&empty);
    assert!(stderr.contains("malformed function name"), "{stderr}");
    assert!(empty.stdout.is_empty());

    for args in [
        &["inspect", "FILE", "--fn"][..],
        &["inspect", "FILE", "--fn=foo"][..],
        &["inspect", "FILE", "--fn", "foo", "--canonical"][..],
        &["inspect", "FILE", "--fn", "foo", "extra"][..],
        &["inspect", "--fn", "foo", "FILE"][..],
    ] {
        let out = src.cli(args);
        let stderr = assert_failure(&out);
        assert!(stderr.contains("usage: sangc v2"), "{args:?}: {stderr}");
        assert!(out.stdout.is_empty());
    }
}

#[test]
fn structured_inspection_roundtrips_selected_utf8_source_and_absolute_spans() {
    use sangc::v2::json::{self, Json};
    let source = r#"fn other() str { "先頭" }
fn foo(x str) str { str_concat(e"東京\t", x) }
fn main() i64 { str_len(foo("世界")) }"#;
    let src = Source::new(source);
    let text = stdout(src.cli(&["inspect", "FILE", "--fn", "foo"]));
    let full = json::parse(&stdout(src.cli(&["inspect", "--json", "FILE"]))).unwrap();
    let data = json::parse(&stdout(
        src.cli(&["inspect", "--json", "FILE", "--fn", "foo"]),
    ))
    .unwrap();
    let brief = json::parse(&stdout(
        src.cli(&["inspect", "FILE", "--fn", "foo", "--brief"]),
    ))
    .unwrap();
    assert_eq!(full.get("source").unwrap().as_str(), Some(source));
    let rev = text.split_whitespace().nth(1).unwrap();
    let start = source.find("fn foo").unwrap();
    let end = source.find("\nfn main").unwrap();
    for doc in [&data, &brief] {
        assert_eq!(doc.get("revision").unwrap().as_str(), Some(rev));
        assert_eq!(
            doc.get("source").unwrap().as_str(),
            Some(&source[start..end])
        );
        assert_eq!(
            doc.get("span"),
            Some(&Json::Arr(vec![
                Json::Num(start as f64),
                Json::Num(end as f64)
            ]))
        );
        let items = doc.get("items").unwrap().as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].as_array().unwrap()[0].as_str(), Some("foo:body"));
    }
    assert!(brief.get("expressions").is_none());
    let rows = data.get("expressions").unwrap().as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let row = rows[1].as_array().unwrap();
    let [id, ty, kind, Json::Num(a), Json::Num(b)] = row else {
        panic!("{row:?}")
    };
    assert_eq!(id.as_str(), Some("foo:tail.arg0"));
    assert_eq!(ty.as_str(), Some("str"));
    assert_eq!(kind.as_str(), Some("cstr"));
    assert_eq!(&source[*a as usize..*b as usize], r#"e"東京\t""#);
    let output = stdout(src.cli(&[
        "patch",
        "--brief",
        "--write",
        "FILE",
        id.as_str().unwrap(),
        rev,
        r#""Hi""#,
    ]));
    let receipt = json::parse(&output).unwrap();
    assert_eq!(receipt.get("written"), Some(&Json::Bool(true)));
    assert!(receipt.get("source").is_none() && !output.contains("Hi"));
    assert_eq!(stdout(src.cli(&["run", "FILE"])), "8\n");
}

#[test]
fn json_inspection_reports_errors_and_excludes_synthetic_or_unrelated_nodes() {
    use sangc::v2::json::{self, Json};
    let src = Source::new(include_str!("../examples/v2/higher_order.sg"));
    let main = stdout(src.cli(&["inspect", "--json", "FILE", "--fn", "main"]));
    assert!(main.contains("$lambda2:tail.r") && !main.contains("apply$i64:tail"));
    for flag in ["--json", "--brief"] {
        let out = src.cli(&["inspect", flag, "FILE", "--fn", "missing"]);
        assert!(!out.status.success() && out.stderr.is_empty());
        let error = json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
        assert_eq!(error.get("ok"), Some(&Json::Bool(false)));
        assert_eq!(
            error.get("diagnostics").unwrap().as_array().unwrap().len(),
            1
        );
    }
    let effects = Source::new(include_str!("../bench/v2/dynamic/effects.sg"));
    let all = stdout(effects.cli(&["inspect", "--json", "FILE"]));
    assert!(!all.contains(",0,0]"), "{all}");
}
