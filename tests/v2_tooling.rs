use sangc::v2::json::{self, Json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Project(PathBuf);

impl Project {
    fn new(source: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-tooling-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("main.sg"), source).unwrap();
        Self(dir)
    }

    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&self.0)
            .arg("v2")
            .args(args)
            .output()
            .unwrap()
    }

    fn json(&self, args: &[&str], ok: bool) -> Json {
        let out = self.cli(args);
        let output = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.stderr.is_empty(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = json::parse(&output).unwrap_or_else(|e| panic!("{args:?}: {e}: {output}"));
        assert_eq!(out.status.code(), Some(if ok { 0 } else { 1 }), "{output}");
        assert_eq!(report.get("ok"), Some(&Json::Bool(ok)), "{output}");
        let diagnostics = report.get("diagnostics").unwrap().as_array().unwrap();
        assert_eq!(diagnostics.is_empty(), ok, "{output}");
        for d in diagnostics {
            assert_eq!(d.get("severity").unwrap().as_str(), Some("error"));
            assert!(d.get("message").unwrap().as_str().is_some());
            assert!(d.get("file").unwrap().as_str().is_some());
            assert!(matches!(d.get("line"), Some(Json::Num(_))));
            assert!(matches!(d.get("col"), Some(Json::Num(_))));
            assert_eq!(d.get("span").unwrap().as_array().unwrap().len(), 2);
        }
        report
    }

    fn inspect(&self) -> String {
        let out = self.cli(&["inspect", "main.sg"]);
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
            .next()
            .unwrap()
            .strip_prefix("revision: ")
            .unwrap()
            .to_owned()
    }

    fn source(&self) -> String {
        fs::read_to_string(self.0.join("main.sg")).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn diagnostic(report: &Json) -> &Json {
    &report.get("diagnostics").unwrap().as_array().unwrap()[0]
}

#[test]
fn check_run_and_build_emit_one_json_document() {
    let p = Project::new("fn main() i64 { arg(0) * 2 }");
    p.json(&["check", "--json", "main.sg"], true);
    let out = p.json(&["run", "main.sg", "--json", "--", "21"], true);
    assert_eq!(out.get("stdout").unwrap().as_str(), Some("42\n"));
    p.json(&["build", "--json", "main.sg", "-o", "bin"], true);
    assert_eq!(
        Command::new(p.0.join("bin"))
            .arg("21")
            .output()
            .unwrap()
            .stdout,
        b"42\n"
    );
    let out = p.json(&["check", "--canonical", "main.sg", "--json"], false);
    assert!(diagnostic(&out)
        .get("message")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("not canonical"));
}

#[test]
fn errors_are_local_to_imported_utf8_source() {
    let p = Project::new("import \"lib.sg\"\nfn main() i64 { f() }");
    let lib = "# 🍎\nfn f() i64 { missing }";
    fs::write(p.0.join("lib.sg"), lib).unwrap();
    for args in [
        &["check", "--json", "main.sg"][..],
        &["run", "--json", "main.sg"],
        &["build", "main.sg", "-o", "bin", "--json"],
        &["patch", "--json", "main.sg", "main:body", "old", "{ 1 }"],
    ] {
        let report = p.json(args, false);
        let d = diagnostic(&report);
        assert!(d.get("file").unwrap().as_str().unwrap().ends_with("lib.sg"));
        assert_eq!(
            d.get("message").unwrap().as_str(),
            Some("unknown variable missing")
        );
        assert_eq!(d.get("line"), Some(&Json::Num(2.)));
        assert_eq!(d.get("col"), Some(&Json::Num(14.)));
        let start = lib.find("missing").unwrap() as f64;
        assert_eq!(
            d.get("span"),
            Some(&Json::Arr(vec![Json::Num(start), Json::Num(start + 7.)]))
        );
    }
    assert!(!p.0.join("bin").exists());
}

#[test]
fn json_run_contains_binary_output_and_runtime_traps() {
    let p = Project::new("fn main() i64 { write_byte(255) }");
    let report = p.json(&["run", "--json", "main.sg"], true);
    assert_eq!(
        report.get("stdout_bytes"),
        Some(&Json::Arr(vec![Json::Num(255.)]))
    );
    let p = Project::new("fn main() i64 { 10 / arg(0) }");
    let report = p.json(&["run", "--json", "main.sg", "--", "0"], false);
    assert!(diagnostic(&report)
        .get("message")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("division by zero"));
}

#[test]
fn body_preview_and_atomic_write_preserve_signature_and_trivia() {
    let original =
        "// keep\nfn twice(n i64) i64 # before\n { n } // after\nfn main() i64 { twice(21) }";
    let p = Project::new(original);
    let revision = p.revision();
    assert!(p.inspect().contains("body twice:body span="));
    let expected = original.replace("{ n }", "{ let x = n; x + n }");
    let out = p.cli(&[
        "patch",
        "main.sg",
        "twice:body",
        &revision,
        "let x = n; x + n",
    ]);
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
    assert_eq!(p.source(), original);
    let report = p.json(
        &[
            "patch",
            "--json",
            "--write",
            "main.sg",
            "twice:body",
            &revision,
            "{ let x = n; x + n }",
        ],
        true,
    );
    assert_eq!(p.source(), expected);
    assert_eq!(
        report.get("patched_revision").unwrap().as_str(),
        Some(p.revision().as_str())
    );
    assert_eq!(p.cli(&["run", "main.sg"]).stdout, b"42\n");
    p.json(
        &[
            "patch",
            "--write",
            "--json",
            "main.sg",
            "twice:body",
            &revision,
            "{ 0 }",
        ],
        false,
    );
    assert_eq!(p.source(), expected);
}

#[test]
fn item_edits_cover_struct_enum_and_function_in_one_transaction() {
    let p = Project::new("struct Point { x i64 }\nenum Choice { A }\nfn main() i64 { 1 }");
    let listing = p.inspect();
    for label in [
        "item Point kind=struct",
        "item Choice kind=enum",
        "item main kind=fn",
    ] {
        assert!(listing.contains(label), "{listing}");
    }
    let rev = p.revision();
    let batch = format!(
        r#"[
        {{"id":"Point","rev":"{rev}","expr":"struct Point {{ x i64, y i64 }}"}},
        {{"id":"Choice","rev":"{rev}","expr":"enum Choice {{ A, B }}"}},
        {{"id":"main","rev":"{rev}","expr":"fn main() i64 {{ let p = Point {{ x: 40, y: 2 }}; p.x + p.y }}"}}
    ]"#
    );
    p.json(
        &["patch", "--write", "--json", "--batch", &batch, "main.sg"],
        true,
    );
    assert!(p.source().contains("enum Choice { A, B }"));
    assert_eq!(p.cli(&["run", "main.sg"]).stdout, b"42\n");
}

#[test]
fn malformed_mistyped_or_overlapping_edits_leave_no_changes() {
    let original = "fn main() i64 { 1 }";
    let p = Project::new(original);
    let rev = p.revision();
    for (id, text) in [
        ("main:body", "{ true }"),
        ("main:body", "{ 1 } fn extra() i64 { 2 }"),
        ("main", "fn main() i64 { 1 } fn extra() i64 { 2 }"),
        ("main", "fn main() i64 {"),
        ("main:tail", "missing"),
    ] {
        p.json(
            &["patch", "--json", "--write", "main.sg", id, &rev, text],
            false,
        );
        assert_eq!(p.source(), original);
    }
    let batch = format!(
        r#"[{{"id":"main:body","rev":"{rev}","expr":"{{ 2 }}"}},{{"id":"main:tail","rev":"{rev}","expr":"3"}}]"#
    );
    p.json(&["patch", "main.sg", "--batch", &batch, "--write"], false);
    assert_eq!(p.source(), original);
    assert_eq!(fs::read_dir(&p.0).unwrap().count(), 1);
}

#[test]
fn transitive_import_change_invalidates_single_and_batch_edits() {
    let original = "import \"lib.sg\"\nfn main() i64 { f() }";
    let p = Project::new(original);
    fs::write(p.0.join("lib.sg"), "import \"leaf.sg\"").unwrap();
    fs::write(p.0.join("leaf.sg"), "fn f() i64 { 1 }").unwrap();
    let rev = p.revision();
    fs::write(p.0.join("leaf.sg"), "fn f() i64 { 2 }").unwrap();
    assert_ne!(p.revision(), rev);
    let batch = format!(r#"[{{"id":"main:tail","rev":"{rev}","expr":"3"}}]"#);
    for args in [
        &[
            "patch",
            "--json",
            "--write",
            "main.sg",
            "main:body",
            &rev,
            "{ 0 }",
        ][..],
        &["patch", "--write", "main.sg", "--batch", &batch],
    ] {
        let report = p.json(args, false);
        assert!(diagnostic(&report)
            .get("message")
            .unwrap()
            .as_str()
            .unwrap()
            .contains("stale revision"));
        assert_eq!(p.source(), original);
    }
    let report = p.json(
        &[
            "patch",
            "--json",
            "--write",
            "main.sg",
            "main:tail",
            &p.revision(),
            "3",
        ],
        true,
    );
    assert_eq!(
        report.get("patched_revision").unwrap().as_str(),
        Some(p.revision().as_str())
    );
}

#[cfg(unix)]
#[test]
fn concurrent_writers_cannot_both_commit_the_same_revision() {
    let p = Project::new("fn main() i64 { 0 }");
    let rev = p.revision();
    let barrier = std::sync::Barrier::new(8);
    let results = std::thread::scope(|scope| {
        let children: Vec<_> = (1..=8)
            .map(|value| {
                let (p, rev, barrier) = (&p, &rev, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    let result = p.cli(&[
                        "patch",
                        "--write",
                        "main.sg",
                        "main:body",
                        rev,
                        &value.to_string(),
                    ]);
                    if !result.status.success() {
                        assert!(String::from_utf8_lossy(&result.stderr).contains("stale revision"));
                    }
                    result
                })
            })
            .collect();
        children
            .into_iter()
            .map(|child| child.join().unwrap())
            .collect::<Vec<_>>()
    });
    let winners: Vec<_> = results.iter().filter(|out| out.status.success()).collect();
    assert_eq!(winners.len(), 1);
    assert_eq!(winners[0].stdout, p.source().as_bytes());
    assert_eq!(fs::read_dir(&p.0).unwrap().count(), 1);
}
