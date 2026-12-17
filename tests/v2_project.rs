use sangc::v2::json::{self, Json};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Workspace(PathBuf);

impl Workspace {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "sang-project-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> String {
        let out = self.invoke(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    }

    fn project(&self) -> Workspace {
        self.ok(&["new", "my app"]);
        Self(self.0.join("my app"))
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn new_check_test_run_build_and_run_standalone() {
    let root = Workspace::new();
    let app = root.project();
    assert_eq!(app.ok(&["fmt", "--check"]), "");
    assert_eq!(app.ok(&["check"]), "");
    assert!(app.ok(&["check", "--json"]).contains("\"ok\":true"));
    assert_eq!(app.ok(&["run"]), "Hello, Sang\n");
    assert_eq!(app.ok(&["run", "--", "--json"]), "Hello, --json\n");
    assert!(app.ok(&["test"]).contains("2 passed, 0 failed"));
    let filtered = app.ok(&["test", "tests/greeting.sg", "--filter", "unicode", "--json"]);
    let report = json::parse(&filtered).unwrap();
    assert_eq!(report.get("passed"), Some(&Json::Num(1.0)));
    assert!(!filtered.contains("test_greeting"));
    app.ok(&["build"]);
    let output = Command::new(app.0.join("target/app"))
        .current_dir(&root.0)
        .arg("世界")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout, "Hello, 世界\n".as_bytes());
    app.ok(&["build", "--native", "-o", "hello.exe"]);
    assert!(fs::read(app.0.join("hello.exe"))
        .unwrap()
        .starts_with(b"MZ"));
}

#[test]
fn module_edits_are_visible_to_tests_and_require_a_fresh_revision() {
    let root = Workspace::new();
    let app = root.project();
    let lib = "src/greeting.sg";
    let test = "tests/greeting.sg";
    app.ok(&["v2", "check", "--lib", lib]);
    app.ok(&["v2", "check", "--lib", test]);
    assert!(!app.invoke(&["v2", "run", lib]).status.success());
    assert!(!app
        .invoke(&["v2", "build", lib, "-o", "bad"])
        .status
        .success());
    assert!(!app.0.join("bad").exists());
    let before = app.ok(&["v2", "inspect", test, "--fn", "test_greeting"]);
    let info = app.ok(&["v2", "inspect", lib, "--fn", "greeting"]);
    let rev = info.split_whitespace().nth(1).unwrap();
    assert!(info.contains("expr greeting:tail.arg0 "));
    app.ok(&[
        "v2",
        "patch",
        "--write",
        lib,
        "greeting:tail.arg0",
        rev,
        "\"Hi, \"",
    ]);
    assert_eq!(app.ok(&["run"]), "Hi, Sang\n");
    assert_eq!(app.invoke(&["test"]).status.code(), Some(1));
    let stale = app.invoke(&[
        "v2",
        "patch",
        "--write",
        test,
        "test_greeting:tail",
        before.split_whitespace().nth(1).unwrap(),
        "true",
    ]);
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("stale revision"));
}

#[test]
fn conditionals_allow_discarded_actions_but_values_need_total_branches() {
    let root = Workspace::new();
    let source = r#"fn main() i64 !io {
    let n = arg(0)
    if n == 1 { println("one") }
    let result = if n < 0 { "negative" } else if n == 0 { "zero" } else { "positive" }
    println(result)
}"#;
    let path = root.0.join("case.sg");
    fs::write(&path, source).unwrap();
    let formatted = root.ok(&["v2", "fmt", "case.sg"]);
    fs::write(&path, &formatted).unwrap();
    assert_eq!(root.ok(&["v2", "fmt", "case.sg"]), formatted);
    root.ok(&["v2", "build", "case.sg", "-o", "case"]);
    for (arg, expected) in [
        ("-1", "negative\n"),
        ("0", "zero\n"),
        ("1", "one\npositive\n"),
    ] {
        assert_eq!(root.ok(&["v2", "run", "case.sg", "--", arg]), expected);
        let aot = Command::new(root.0.join("case")).arg(arg).output().unwrap();
        assert!(aot.status.success());
        assert_eq!(aot.stdout, expected.as_bytes());
    }
    fs::write(path, "fn main() i64 { let x = if true { 1 }; x }").unwrap();
    assert!(!root.invoke(&["v2", "check", "case.sg"]).status.success());
}

#[test]
fn refuses_to_overwrite_projects_or_imported_sources() {
    let root = Workspace::new();
    let app = root.project();
    let path = app.0.join("src/greeting.sg");
    let before = fs::read(&path).unwrap();
    assert!(!root.invoke(&["new", "my app"]).status.success());
    assert!(!app
        .invoke(&["build", "-o", "src/greeting.sg"])
        .status
        .success());
    assert_eq!(fs::read(path).unwrap(), before);
    assert!(!root.invoke(&["build"]).status.success());
    assert!(!root.0.join("target").exists());
}

#[test]
fn reports_false_traps_and_invalid_tests_without_losing_later_results() {
    let root = Workspace::new();
    let app = root.project();
    fs::write(
        app.0.join("tests/fail.sg"),
        r#"
fn test_false() bool { false }
fn test_trap() bool { str_byte_at("", 0) == 0 }
fn test_after() bool { true }
"#,
    )
    .unwrap();
    fs::write(
        app.0.join("tests/bad.sg"),
        "fn test_bad(x i64) bool { true }",
    )
    .unwrap();
    let out = app.invoke(&["test", "--json"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stderr.is_empty());
    let text = String::from_utf8(out.stdout).unwrap();
    let report = json::parse(&text).unwrap();
    assert_eq!(report.get("ok"), Some(&Json::Bool(false)));
    assert_eq!(report.get("passed"), Some(&Json::Num(3.0)));
    assert_eq!(report.get("failed"), Some(&Json::Num(3.0)));
    assert!(text.contains("returned false") && text.contains("out of bounds"));
    assert!(text.contains("expected fn test_bad() bool"));
    for args in [
        &["test", "tests/greeting.sg", "--filter", "absent", "--json"][..],
        &["test", "--filter", "--json"],
        &["test", "not-there.sg", "--json"],
    ] {
        let out = app.invoke(args);
        assert_eq!(out.status.code(), Some(1));
        let report = json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
        assert_eq!(report.get("ok"), Some(&Json::Bool(false)));
    }
}

#[test]
fn fmt_checks_all_modules_before_writing_and_is_idempotent() {
    let root = Workspace::new();
    let app = root.project();
    let lib = app.0.join("src/greeting.sg");
    let unformatted = "fn greeting(name str)str{name}";
    fs::write(&lib, unformatted).unwrap();
    assert!(!app.invoke(&["fmt", "--check"]).status.success());
    assert_eq!(fs::read_to_string(&lib).unwrap(), unformatted);
    let nested = app.0.join("src/nested");
    fs::create_dir(&nested).unwrap();
    fs::write(nested.join("mod.sg"), "fn broken(").unwrap();
    assert!(!app.invoke(&["fmt", "--write"]).status.success());
    assert_eq!(fs::read_to_string(&lib).unwrap(), unformatted);
    fs::write(nested.join("mod.sg"), "fn other()i64{42}").unwrap();
    let changed = app.ok(&["fmt", "--write"]);
    assert!(changed.contains("greeting.sg") && changed.contains("mod.sg"));
    assert_eq!(app.ok(&["fmt", "--write"]), "");
    assert_eq!(app.ok(&["fmt"]), "");
}

#[test]
fn wordcount_matches_utf8_and_reports_usage_and_io_failures() {
    let root = Workspace::new();
    let file = root.0.join("data file.txt");
    fs::write(&file, "one\t東京\r\nthree").unwrap();
    let exe = root.0.join("wc");
    let src = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/v2/wordcount/src/main.sg"
    );
    let path = file.to_str().unwrap();
    root.ok(&["v2", "build", src, "-o", exe.to_str().unwrap()]);
    for (args, code, expected) in [
        (&[path][..], 0, "1 3 17\n"),
        (&[][..], 2, ""),
        (&["missing.txt"][..], 1, ""),
    ] {
        let mut jit = vec!["v2", "run", src, "--"];
        jit.extend_from_slice(args);
        for out in [
            root.invoke(&jit),
            Command::new(&exe)
                .current_dir(&root.0)
                .args(args)
                .output()
                .unwrap(),
        ] {
            assert_eq!(out.status.code(), Some(code), "{out:?}");
            assert_eq!(out.stdout, expected.as_bytes());
            assert_eq!(out.stderr.is_empty(), code == 0);
        }
    }
}

#[test]
fn wordcount_streams_past_refill_boundaries_including_nul() {
    let root = Workspace::new();
    let src = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/v2/wordcount/src/main.sg"
    );
    let exe = root.0.join("stream");
    root.ok(&["v2", "build", src, "-o", "stream"]);
    let input = root.0.join("stdin");
    let mut data = vec![b'a'; 8191];
    data.extend_from_slice(b"\r\nb\0c d\xff");
    for (payload, expected) in [(&data[..], "1 3 8199\n"), (&[][..], "0 0 0\n")] {
        fs::write(&input, payload).unwrap();
        let mut jit = Command::new(env!("CARGO_BIN_EXE_sangc"));
        jit.args(["v2", "run", src, "--"]);
        for cmd in [&mut jit, &mut Command::new(&exe)] {
            let out = cmd
                .arg("-")
                .stdin(fs::File::open(&input).unwrap())
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            assert_eq!(out.stdout, expected.as_bytes());
        }
    }
}

#[test]
fn project_json_tracks_program_streams_exit_status_and_build_errors() {
    let root = Workspace::new();
    let app = root.project();
    let report = |dir: &Workspace, args: &[&str], ok: bool| {
        let out = dir.invoke(args);
        assert_eq!(out.status.success(), ok, "{out:?}");
        assert!(out.stderr.is_empty(), "{out:?}");
        let doc = json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
        assert_eq!(doc.get("ok"), Some(&Json::Bool(ok)));
        doc
    };
    report(&root, &["build", "--json"], false);
    assert!(!root.0.join("target").exists());
    report(&app, &["build", "--json"], true);
    report(&app, &["build", "-o", "other", "--json", "-g"], true);
    let out = report(&app, &["run", "--json", "--", "--json"], true);
    assert_eq!(out.get("stdout").unwrap().as_str(), Some("Hello, --json\n"));
    assert_eq!(out.get("exit_code"), Some(&Json::Num(0.)));
    let main = app.0.join("src/main.sg");
    fs::write(
        &main,
        r#"fn main() i64 !io {
        write_byte(255)
        eprintln("入力エラー")
        exit(23)
    }"#,
    )
    .unwrap();
    let out = report(&app, &["run", "--json"], false);
    assert_eq!(out.get("exit_code"), Some(&Json::Num(23.)));
    assert_eq!(
        out.get("stdout_bytes"),
        Some(&Json::Arr(vec![Json::Num(255.)]))
    );
    assert_eq!(out.get("stderr").unwrap().as_str(), Some("入力エラー\n"));
    fs::write(&main, "fn main() i64 { missing }").unwrap();
    let out = report(&app, &["build", "--json"], false);
    assert_eq!(
        out.get("diagnostics").unwrap().as_array().unwrap()[0].get("line"),
        Some(&Json::Num(1.))
    );
}

#[test]
fn stats_streams_integer_lines_and_reports_input_and_range_errors() {
    let root = Workspace::new();
    let app = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/v2/stats");
    let compiler = env!("CARGO_BIN_EXE_sangc");
    let exe = root.0.join("stats");
    let build = Command::new(compiler)
        .current_dir(app)
        .args(["build", "-o"])
        .arg(&exe)
        .output()
        .unwrap();
    assert!(build.status.success(), "{build:?}");
    let input = root.0.join("stdin");
    let many = "+3\n".repeat(100_001);
    let usage = "usage: stats [WORKERS] (1..64)\n";
    for (args, data, code, stdout, stderr) in [
        (
            &[][..],
            "8\n-2\r\n+3",
            0,
            "count=3 sum=9 min=-2 max=8\n",
            "",
        ),
        (
            &["4"],
            many.as_str(),
            0,
            "count=100001 sum=300003 min=3 max=3\n",
            "",
        ),
        (
            &["2"],
            "9223372036854775807\n1\n-1\n",
            0,
            "count=3 sum=9223372036854775807 min=-1 max=9223372036854775807\n",
            "",
        ),
        (
            &["3"],
            "9223372036854775807\n1",
            1,
            "",
            "sum exceeds i64 range\n",
        ),
        (
            &[],
            "-9223372036854775808\n-1",
            1,
            "",
            "sum exceeds i64 range\n",
        ),
        (&[], "", 1, "", "expected at least one integer\n"),
        (&[], "1\n\n3", 1, "", "line 2: invalid integer\n"),
        (&[], "9\n2\n99\0\n", 1, "", "line 3: line contains NUL\n"),
        (
            &[],
            "9223372036854775808",
            1,
            "",
            "line 1: invalid integer\n",
        ),
        (&["0"], "1", 2, "", usage),
        (&["65"], "", 2, "", usage),
        (&["x"], "", 2, "", usage),
        (&["4", "8"], "", 2, "", usage),
    ] {
        fs::write(&input, data).unwrap();
        let mut jit = Command::new(compiler);
        jit.current_dir(app).args(["run", "--"]);
        for cmd in [&mut jit, &mut Command::new(&exe)] {
            let out = cmd
                .args(args)
                .stdin(fs::File::open(&input).unwrap())
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(code), "{cmd:?}: {out:?}");
            assert_eq!(out.stdout, stdout.as_bytes(), "{cmd:?}");
            assert_eq!(out.stderr, stderr.as_bytes(), "{cmd:?}");
        }
    }
}

#[test]
fn patch_test_checks_candidate_and_callers_before_writing() {
    let root = Workspace::new();
    let app = root.project();
    let file = "src/greeting.sg";
    let original = fs::read_to_string(app.0.join(file)).unwrap();
    let inspect = app.ok(&["v2", "inspect", "--brief", file, "--fn", "greeting"]);
    let report = json::parse(&inspect).unwrap();
    let rev = report.get("revision").unwrap().as_str().unwrap();
    let candidate = r#"str_concat("Hello,", str_concat(" ", name))"#;
    let edit = |target: &str, value: &str, write: bool, ok: bool| {
        let mut args = vec!["v2", "patch", "--brief", "--test", file, target, rev, value];
        if write {
            args.push("--write");
        }
        let out = app.invoke(&args);
        assert_eq!(out.status.success(), ok, "{out:?}");
        assert!(out.stderr.is_empty(), "{out:?}");
        let doc = json::parse(&String::from_utf8(out.stdout).unwrap()).unwrap();
        assert_eq!(doc.get("ok"), Some(&Json::Bool(ok)));
        assert!(doc.get("source").is_none());
        if !write || !ok {
            assert_eq!(fs::read_to_string(app.0.join(file)).unwrap(), original);
        }
        doc
    };
    let wrong = edit("greeting:tail.arg0", r#""Hi, ""#, true, false);
    let why = wrong.get("diagnostics").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .as_str()
        .unwrap();
    assert!(
        why.contains("2 of 2 tests failed") && why.contains("test_unicode"),
        "{why}"
    );
    // Changing a signature is locally legal. Check the application that imports it.
    let broken = edit(
        "greeting",
        "fn greeting(name i64) i64 { name }",
        true,
        false,
    );
    assert!(broken.get("diagnostics").unwrap().as_array().unwrap()[0]
        .get("file")
        .unwrap()
        .as_str()
        .unwrap()
        .ends_with("main.sg"));
    let helper = app.0.join("tests/helper.sg");
    fs::write(&helper, r#"import "../src/main.sg""#).unwrap();
    let invalid = edit("greeting:body", candidate, true, false);
    assert!(format!("{invalid:?}").contains("must not import main"));
    assert_eq!(fs::read_to_string(app.0.join(file)).unwrap(), original);
    fs::remove_file(helper).unwrap();
    let preview = edit("greeting:body", candidate, false, true);
    assert_eq!(preview.get("written"), Some(&Json::Bool(false)));
    assert_eq!(preview.get("tests_passed"), Some(&Json::Num(2.0)));
    let written = edit("greeting:body", candidate, true, true);
    assert_eq!(
        preview.get("patched_revision"),
        written.get("patched_revision")
    );
    assert_eq!(written.get("written"), Some(&Json::Bool(true)));
    assert!(fs::read_to_string(app.0.join(file))
        .unwrap()
        .contains(candidate));
    assert_eq!(app.ok(&["run", "--", "Ada"]), "Hello, Ada\n");
}

#[test]
fn patch_test_sees_test_edits_and_transitive_imports_and_rejects_empty_suites() {
    let root = Workspace::new();
    let app = root.project();
    let lib = "src/greeting.sg";
    let test = "tests/greeting.sg";
    let test_path = app.0.join(test);
    fs::write(app.0.join("src/bridge.sg"), "import \"greeting.sg\"\n").unwrap();
    fs::write(
        &test_path,
        "import \"../src/bridge.sg\"\nfn test_one() bool { str_eq(greeting(\"a\"), \"Hello, a\") }",
    )
    .unwrap();
    for (file, id, expr) in [
        (lib, "greeting:tail.arg0", r#""Oops, ""#),
        (test, "test_one:tail", "false"),
    ] {
        let original = fs::read_to_string(app.0.join(file)).unwrap();
        let rev = app
            .ok(&["v2", "inspect", file])
            .split_whitespace()
            .nth(1)
            .unwrap()
            .to_owned();
        let batch = format!(
            r#"[{{"id":"{id}","rev":"{rev}","expr":"{}"}}]"#,
            json::escape(expr)
        );
        let out = app.invoke(&["v2", "patch", "--test", "--write", file, "--batch", &batch]);
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        assert!(String::from_utf8(out.stdout)
            .unwrap()
            .contains("test_one: returned false"));
        assert_eq!(fs::read_to_string(app.0.join(file)).unwrap(), original);
    }
    fs::write(&test_path, "fn helper() bool { true }").unwrap();
    let rev = app
        .ok(&["v2", "inspect", lib])
        .split_whitespace()
        .nth(1)
        .unwrap()
        .to_owned();
    let out = app.invoke(&[
        "v2",
        "patch",
        "--test",
        "--write",
        lib,
        "greeting:tail.arg0",
        &rev,
        r#""Hi, ""#,
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no matching tests"));
    assert_eq!(app.ok(&["run"]), "Hello, Sang\n");
}

#[test]
fn check_all_compiles_each_test_root_without_running_it() {
    let root = Workspace::new();
    let app = root.project();
    for file in ["first.sg", "second.sg"] {
        fs::write(
            app.0.join("tests").join(file),
            "fn test_trap() bool { 1 / 0 == 0 }",
        )
        .unwrap();
    }
    let doc = json::parse(&app.ok(&["check", "--all", "--json"])).unwrap();
    assert_eq!(doc.get("checked"), Some(&Json::Num(4.0)));
    assert_eq!(doc.get("ok"), Some(&Json::Bool(true)));
    fs::write(app.0.join("tests/first.sg"), "fn test_bad() i64 { 42 }").unwrap();
    fs::write(
        app.0.join("tests/second.sg"),
        "fn test_trap() bool { absent() }",
    )
    .unwrap();
    app.ok(&["check"]);
    let out = app.invoke(&["check", "--json", "--all"]);
    assert_eq!(out.status.code(), Some(1));
    let report = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        json::parse(&report).unwrap().get("ok"),
        Some(&Json::Bool(false))
    );
    assert!(
        report.contains("expected fn test_bad() bool")
            && report.contains("unknown function absent"),
        "{report}"
    );
    assert!(report.find("first.sg").unwrap() < report.find("second.sg").unwrap());
    assert!(out.stderr.is_empty());
}

#[test]
fn check_all_allows_apps_without_tests_and_rejects_imported_entries() {
    let app = Workspace::new();
    fs::create_dir(app.0.join("src")).unwrap();
    fs::write(app.0.join("src/main.sg"), "fn main() i64 { 7 }").unwrap();
    assert!(app.ok(&["check", "--all"]).is_empty());
    fs::create_dir(app.0.join("tests")).unwrap();
    fs::write(
        app.0.join("tests/bad.sg"),
        r#"import "../src/main.sg"
fn test_entry() bool { true }"#,
    )
    .unwrap();
    let out = app.invoke(&["check", "--all"]);
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("must not import main"),
        "{out:?}"
    );
}

#[test]
fn list_tests_filters_without_running_or_reporting_passes() {
    let root = Workspace::new();
    let app = root.project();
    fs::write(
        app.0.join("tests/list.sg"),
        "fn test_trap() bool { 1 / 0 == 0 }\nfn test_other() bool { false }",
    )
    .unwrap();
    assert_eq!(
        app.ok(&["test", "--list", "--filter", "trap"]).trim(),
        "tests/list.sg::test_trap"
    );
    let output = app.ok(&["test", "tests/list.sg", "--list", "--json"]);
    let doc = json::parse(&output).unwrap();
    assert_eq!(doc.get("ok"), Some(&Json::Bool(true)));
    assert!(doc.get("passed").is_none());
    assert!(output.find("test_trap").unwrap() < output.find("test_other").unwrap());
}
