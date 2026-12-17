use sangc::v2::json;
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
            "sang-v2-compact-test-{}-{}.sg",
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

    fn run_stdout(&self) -> Vec<u8> {
        let out = self.cli(&["run", "FILE"]);
        assert_success(&out);
        out.stdout
    }

    fn fmt(&self) -> String {
        let out = self.cli(&["fmt", "FILE"]);
        assert_success(&out);
        String::from_utf8(out.stdout).unwrap()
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

fn run_value(source: &str) -> String {
    let src = Source::new(source);
    String::from_utf8(src.run_stdout()).unwrap()
}

// --- compound assignment -------------------------------------------------

#[test]
fn compound_assignment_operators_accumulate_on_scalars() {
    let value = run_value(
        "fn main() i64 {
    mut a = 100;
    a += 5;
    a -= 3;
    a *= 4;
    a /= 2;
    a %= 7;
    a
}
",
    );
    // 100+5-3 = 102; 102*4 = 408; 408/2 = 204; 204%7 = 1
    assert_eq!(value, "1\n");
}

#[test]
fn compound_assignment_works_on_buffer_elements_and_struct_fields() {
    let value = run_value(
        "struct P { x i64, y i64 }
fn main() i64 {
    mut b = buffer(3, 1);
    b[0] += 10;
    b[1] -= 2;
    b[2] *= 5;
    mut p = P { x: 1, y: 2 };
    p.x += 100;
    p.y *= 3;
    b[0] + b[1] + b[2] + p.x + p.y
}
",
    );
    // b = [11, -1, 5]; p = (101, 6)
    assert_eq!(value, "122\n");
}

#[test]
fn compound_assignment_inside_loops_matches_expanded_form() {
    let value = run_value(
        "fn main() i64 {
    mut sum = 0;
    for i in 0..10 {
        sum += i * i;
    }
    sum
}
",
    );
    assert_eq!(value, "285\n");
    let expanded = run_value(
        "fn main() i64 {
    mut sum = 0;
    for i in 0..10 {
        sum = sum + i * i;
    }
    sum
}
",
    );
    assert_eq!(value, expanded);
}

#[test]
fn compound_division_and_remainder_trap_on_zero_like_binary_operators() {
    for source in [
        "fn main() i64 {\n    mut a = 10;\n    a /= 0;\n    a\n}\n",
        "fn main() i64 {\n    mut a = 10;\n    a %= 0;\n    a\n}\n",
        "fn main() i64 {\n    mut b = buffer(1, 1);\n    b[0] /= 0;\n    b[0]\n}\n",
    ] {
        let src = Source::new(source);
        let out = src.cli(&["run", "FILE"]);
        let stderr = assert_failure(&out);
        assert!(stderr.contains("division by zero"), "{stderr}");
    }
}

#[test]
fn indexed_compound_division_and_remainder_preserve_trap_diagnostics() {
    for op in ["/=", "%="] {
        let src = Source::new(&format!(
            "fn main() i64 {{ mut b = buffer(1, -9223372036854775808); b[0] {op} arg(0); b[0] }}"
        ));
        for (arg, diagnostic) in [
            ("0", "division by zero"),
            ("-1", "integer division overflow"),
        ] {
            let out = src.cli(&["run", "FILE", "--", arg]);
            let message = assert_failure(&out);
            assert!(message.contains(diagnostic), "{op} {arg}: {message}");
        }
    }
}

#[test]
fn compound_assignment_updates_a_captured_handler_binding() {
    let value = run_value(
        "effect State {
    op get() i64
    op set(value i64) i64
}

fn add(n i64) i64 !State {
    let current = perform State::get();
    perform State::set(current + n)
}

fn main() i64 {
    mut total = 0;
    let counted = handle {
        add(7);
        add(11);
        perform State::get()
    } with {
        State::get() => resume(total),
        State::set(value) => {
            total += value;
            resume(0)
        }
    };
    counted
}
",
    );
    // total accumulates 0+7 then 7+18 = 25.
    assert_eq!(value, "25\n");
}

#[test]
fn compound_assignment_rejects_non_i64_targets_and_immutable_bindings() {
    let src = Source::new("fn main() i64 {\n    mut b = true;\n    b += 1;\n    0\n}\n");
    let stderr = assert_failure(&src.cli(&["check", "FILE"]));
    assert!(
        stderr.contains("compound assignment to b expects i64, got bool"),
        "{stderr}"
    );

    let src = Source::new("fn main() i64 {\n    let a = 1;\n    a += 1;\n    a\n}\n");
    let stderr = assert_failure(&src.cli(&["check", "FILE"]));
    assert!(
        stderr.contains("cannot assign immutable binding a"),
        "{stderr}"
    );
}

#[test]
fn fmt_normalizes_compound_assignment_spacing_and_stays_idempotent() {
    let src = Source::new("fn main()i64{mut a=1;a+=2;a-=1;a*=3;a/=2;a%=4;a}\n");
    let formatted = src.fmt();
    assert!(formatted.contains("a += 2;"), "{formatted}");
    assert!(formatted.contains("a %= 4;"), "{formatted}");
    let reparsed = Source::new(&formatted);
    assert_eq!(reparsed.fmt(), formatted);
    // a = 1; +2 = 3; -1 = 2; *3 = 6; /2 = 3; %4 = 3
    assert_eq!(reparsed.run_stdout(), b"3\n");
}

// --- implicit return of the final expression -------------------------------

#[test]
fn final_expression_is_the_implicit_return_of_a_non_void_function() {
    assert_eq!(
        run_value("fn f() i64 { 42 }\nfn main() i64 { f() }\n"),
        "42\n"
    );
    assert_eq!(
        run_value(
            "fn f(x i64) i64 { if x > 0 { x * 2 } else { -x } }
fn main() i64 { f(21) + f(-5) }
"
        ),
        "47\n"
    );
    assert_eq!(
        run_value("fn g() i64 { let a = 2; a + 3 }\nfn main() i64 { g() }\n"),
        "5\n"
    );
}

#[test]
fn non_void_function_without_a_tail_expression_is_rejected() {
    let src = Source::new("fn f() i64 {\n    let x = 1;\n}\nfn main() i64 { f() }\n");
    let stderr = assert_failure(&src.cli(&["check", "FILE"]));
    assert!(stderr.contains("f returns i64, got unit"), "{stderr}");
}

// --- grouped parameters ----------------------------------------------------

#[test]
fn grouped_parameters_of_one_type_parse_and_run() {
    assert_eq!(
        run_value("fn add(x, y i64) i64 { x + y }\nfn main() i64 { add(20, 22) }\n"),
        "42\n"
    );
    assert_eq!(
        run_value(
            "fn dot(a, b [i64]) i64 {
    mut s = 0;
    for i in 0..len(a) {
        s += a[i] * b[i];
    }
    s
}
fn main() i64 {
    let a = buffer(2, 3);
    let b = buffer(2, 5);
    dot(a, b)
}
"
        ),
        "30\n"
    );
}

#[test]
fn fmt_canonicalizes_repeated_types_into_grouped_parameters() {
    let src = Source::new(
        "fn add(x i64, y i64) i64 { x + y }
fn mix(a i64, b bool, c, d i64) i64 { a }
fn dot(a [i64], b [i64]) i64 { 0 }
fn triple(p i64, q i64, r i64) i64 { p + q + r }
fn main() i64 { add(1, 2) }
",
    );
    let formatted = src.fmt();
    assert!(formatted.contains("fn add(x, y i64) i64 {"), "{formatted}");
    assert!(
        formatted.contains("fn mix(a i64, b bool, c, d i64) i64 {"),
        "{formatted}"
    );
    assert!(
        formatted.contains("fn dot(a, b [i64]) i64 {"),
        "{formatted}"
    );
    assert!(
        formatted.contains("fn triple(p, q, r i64) i64 {"),
        "{formatted}"
    );

    let reparsed = Source::new(&formatted);
    assert_eq!(reparsed.fmt(), formatted, "formatting must be idempotent");
    reparsed.cli(&["check", "FILE"]);
    assert_eq!(reparsed.run_stdout(), b"3\n");
}

// --- --canonical -----------------------------------------------------------

#[test]
fn check_and_build_reject_non_canonical_sources_with_a_diagnostic() {
    let canonical = Source::new("fn main() i64 { 42 }\n").fmt();
    let good = Source::new(&canonical);
    assert_success(&good.cli(&["check", "FILE", "--canonical"]));
    assert_success(&good.cli(&["check", "--canonical", "FILE"]));

    let plain = Source::new("fn main()i64{42}\n");
    // Without the flag the same file is accepted.
    assert_success(&plain.cli(&["check", "FILE"]));
    let stderr = assert_failure(&plain.cli(&["check", "FILE", "--canonical"]));
    assert!(stderr.contains("not canonical"), "{stderr}");
    assert!(stderr.contains("sangc v2 fmt"), "{stderr}");
    assert!(stderr.contains(":1:"), "{stderr}");

    let binary = good.0.with_extension("bin");
    let build = [
        "build",
        "FILE",
        "-o",
        binary.to_str().unwrap(),
        "--canonical",
    ];
    let stderr = assert_failure(&plain.cli(&build));
    assert!(stderr.contains("not canonical"), "{stderr}");
    assert!(!binary.exists());

    // A canonical source builds with the flag and the binary runs.
    let out = good.cli(&build);
    assert_success(&out);
    let run = Command::new(&binary).output().unwrap();
    fs::remove_file(binary).unwrap();
    assert!(run.status.success());
    assert_eq!(run.stdout, b"42\n");
}

#[test]
fn canonical_check_accepts_compound_ops_and_grouped_params() {
    let source = "fn add(x, y i64) i64 {\n    x + y\n}\n\nfn main() i64 {\n    mut s = 0;\n    s += add(20, 22);\n    s\n}\n";
    let src = Source::new(source);
    // The hand-written layout above is already canonical.
    assert_success(&src.cli(&["check", "FILE", "--canonical"]));
    assert_eq!(src.run_stdout(), b"42\n");
}

// --- v2 patch --batch -----------------------------------------------------

fn batch_json(out: &Output) -> json::Json {
    assert!(
        out.status.success() || !out.status.success(),
        "batch output must be JSON on stdout"
    );
    let text = String::from_utf8(out.stdout.clone()).unwrap();
    json::parse(&text).unwrap_or_else(|e| panic!("stdout is not valid JSON: {e}\n{text}"))
}

fn field<'a>(value: &'a json::Json, key: &str) -> &'a json::Json {
    value.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

#[test]
fn patch_batch_applies_multiple_edits_atomically_and_reports_json() {
    let src = Source::new(
        "fn add(a, b i64) i64 {
    a + b
}

fn main() i64 {
    let x = add(1, 2);
    x * 10
}
",
    );
    let rev = src.revision();
    let batch = format!(
        "[{{\"id\": \"add:tail.l\", \"rev\": \"{rev}\", \"expr\": \"a * 2\"}}, \
         {{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"x + 1\"}}]"
    );
    // Both argument orders are accepted.
    for args in [
        vec!["patch", "FILE", "--batch", batch.as_str()],
        vec!["patch", "--batch", batch.as_str(), "FILE"],
    ] {
        let out = src.cli(&args);
        assert_success(&out);
        let report = batch_json(&out);
        assert_eq!(field(&report, "ok"), &json::Json::Bool(true));
        assert_eq!(field(&report, "revision").as_str(), Some(rev.as_str()));
        let edits = field(&report, "edits").as_array().unwrap();
        assert_eq!(edits.len(), 2);
        let source = field(&report, "source").as_str().unwrap();
        assert!(source.contains("a * 2 + b"), "{source}");
        assert!(source.contains("x + 1"), "{source}");
        let patched = Source::new(source);
        // add(1,2) = 1*2+2 = 4; 4 + 1 = 5
        assert_eq!(patched.run_stdout(), b"5\n");
    }
}

#[test]
fn patch_batch_reads_the_request_from_a_json_file_path() {
    let src = Source::new("fn main() i64 {\n    6 * 7\n}\n");
    let rev = src.revision();
    let path = std::env::temp_dir().join(format!("sang-v2-batch-test-{}.json", std::process::id()));
    fs::write(
        &path,
        format!("[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"40 + 2\"}}]"),
    )
    .unwrap();
    let out = src.cli(&["patch", "--batch", path.to_str().unwrap(), "FILE"]);
    let _ = fs::remove_file(&path);
    assert_success(&out);
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(true));
    let patched = Source::new(field(&report, "source").as_str().unwrap());
    assert_eq!(patched.run_stdout(), b"42\n");
}

#[test]
fn patch_batch_rejects_stale_revisions_unknown_ids_overlaps_and_bad_json() {
    let src = Source::new("fn main() i64 {\n    let x = 1 + 2;\n    x * 10\n}\n");
    let rev = src.revision();

    // Stale revision on one edit fails the whole transaction.
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!(
            "[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"1\"}}, \
             {{\"id\": \"main:let0.l\", \"rev\": \"0000\", \"expr\": \"5\"}}]"
        ),
    ]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(false));
    let diagnostics = field(&report, "diagnostics").as_array().unwrap();
    assert_eq!(diagnostics.len(), 1);
    assert!(field(&diagnostics[0], "message")
        .as_str()
        .unwrap()
        .contains("stale revision"),);

    // Unknown id.
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!("[{{\"id\": \"main:nope\", \"rev\": \"{rev}\", \"expr\": \"1\"}}]"),
    ]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(false));
    assert!(field(&report, "diagnostics").as_array().unwrap()[0]
        .get("message")
        .and_then(json::Json::as_str)
        .unwrap()
        .contains("unknown expression id"));

    // Overlapping edits.
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!(
            "[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"1\"}}, \
             {{\"id\": \"main:tail.l\", \"rev\": \"{rev}\", \"expr\": \"2\"}}]"
        ),
    ]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert!(field(&report, "diagnostics").as_array().unwrap()[0]
        .get("message")
        .and_then(json::Json::as_str)
        .unwrap()
        .contains("overlaps"));

    // Malformed JSON.
    let out = src.cli(&["patch", "FILE", "--batch", "[{\"id\": "]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(false));
    assert!(!field(&report, "diagnostics").as_array().unwrap().is_empty());

    // A replacement that does not parse.
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!("[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"1 +\"}}]"),
    ]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(false));

    // A batch whose result would not typecheck is rejected atomically.
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!("[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"true\"}}]"),
    ]);
    assert!(!out.status.success());
    let report = batch_json(&out);
    assert_eq!(field(&report, "ok"), &json::Json::Bool(false));
    let diagnostics = field(&report, "diagnostics").as_array().unwrap();
    assert!(!diagnostics.is_empty());
    // The original file is untouched: patch previews never write.
    assert_eq!(
        fs::read_to_string(&src.0).unwrap(),
        "fn main() i64 {\n    let x = 1 + 2;\n    x * 10\n}\n"
    );
}

#[test]
fn patch_batch_result_is_revision_stable_and_reinspectable() {
    let src = Source::new("fn main() i64 {\n    1 + 2\n}\n");
    let rev = src.revision();
    let out = src.cli(&[
        "patch",
        "FILE",
        "--batch",
        &format!("[{{\"id\": \"main:tail\", \"rev\": \"{rev}\", \"expr\": \"6 * 7\"}}]"),
    ]);
    assert_success(&out);
    let report = batch_json(&out);
    let patched = Source::new(field(&report, "source").as_str().unwrap());
    // The reported patched revision matches a fresh inspect of the new source.
    assert_eq!(
        patched.revision(),
        field(&report, "patched_revision").as_str().unwrap()
    );
    // The patched source is itself canonical, so --canonical accepts it.
    assert_success(&patched.cli(&["check", "FILE", "--canonical"]));
    assert_eq!(patched.run_stdout(), b"42\n");
}

#[test]
fn shortening_batch_edit_preserves_later_spans() {
    let src = Source::new("fn main() i64 { 12345 + 6 }\n");
    let rev = src.revision();
    let batch = format!(
        r#"[{{"id":"main:tail.l","rev":"{rev}","expr":"2"}},{{"id":"main:tail.r","rev":"{rev}","expr":"40"}}]"#
    );
    let out = src.cli(&["patch", "FILE", "--batch", &batch]);
    assert_success(&out);
    assert_eq!(
        field(&batch_json(&out), "source").as_str(),
        Some("fn main() i64 { 2 + 40 }\n")
    );
}

#[test]
fn compound_target_is_hidden_and_batch_refusal_is_atomic() {
    let source = "fn main() i64 { mut x = 0; mut y = 1; x += 12345; x }\n";
    let src = Source::new(source);
    let rev = src.revision();
    let inspect = String::from_utf8(src.cli(&["inspect", "FILE"]).stdout).unwrap();
    for id in ["main:assign0", "main:assign0.l"] {
        assert!(!inspect.contains(&format!("expr {id} ")), "{inspect}");
        let out = src.cli(&["patch", "FILE", id, &rev, "y"]);
        assert!(assert_failure(&out).contains("unknown expression id"));
        let batch = format!(
            r#"[{{"id":"main:tail","rev":"{rev}","expr":"0"}},{{"id":"{id}","rev":"{rev}","expr":"y"}}]"#
        );
        let out = src.cli(&["patch", "FILE", "--batch", &batch]);
        assert!(!out.status.success());
        let report = batch_json(&out);
        assert_eq!(field(&report, "ok"), &json::Json::Bool(false));
        assert!(report.get("source").is_none());
        assert_eq!(fs::read_to_string(&src.0).unwrap(), source);
    }
    let out = src.cli(&["patch", "FILE", "main:assign0.r", &rev, "y + 41"]);
    assert_success(&out);
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        source.replace("12345", "y + 41")
    );
}

#[test]
fn canonical_after_separator_is_a_program_argument() {
    let src = Source::new("fn main() i64 { arg(0) }\n");
    let out = src.cli(&["run", "FILE", "--", "--canonical", "42"]);
    assert!(assert_failure(&out).contains("invalid integer argument 0"));
}

#[test]
fn indexed_compound_checks_index_once_before_rhs_effects() {
    let src = Source::new(
        "fn index() i64 { write_byte(73); arg(0) }
fn rhs() i64 { write_byte(82); 2 }
fn main() i64 {
    mut b = buffer(1, 40);
    b[index()] += rhs();
    write_byte(b[0])
}
",
    );
    let ok = src.cli(&["run", "FILE", "--", "0"]);
    assert_success(&ok);
    assert_eq!(ok.stdout, b"IR*");
    let bad = src.cli(&["run", "FILE", "--", "3"]);
    assert!(assert_failure(&bad).contains("index out of bounds"));
    assert_eq!(bad.stdout, b"I");
}

#[test]
fn seven_with_extreme_constant_divisors_matches_on_jit_and_aot() {
    for (expr, want) in [
        ("arg(0) / -1", -7),
        ("arg(0) % -1", 0),
        ("arg(0) / -9223372036854775808", 0),
        ("arg(0) % -9223372036854775808", 7),
    ] {
        let src = Source::new(&format!("fn main() i64 {{ {expr} }}\n"));
        let binary = Source(src.0.with_extension("bin"));
        assert_success(&src.cli(&["build", "FILE", "-o", binary.0.to_str().unwrap()]));
        for out in [
            src.cli(&["run", "FILE", "--", "7"]),
            Command::new(&binary.0).arg("7").output().unwrap(),
        ] {
            assert_success(&out);
            assert_eq!(out.stdout, format!("{want}\n").as_bytes(), "{expr}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn canonical_build_compiles_the_source_it_checked() {
    use std::{io::Write, process::Stdio};
    let binary = Source::new("");
    // A second read of this pipe returns EOF.
    let mut build = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .args(["v2", "build", "/dev/stdin", "--canonical", "-o"])
        .arg(&binary.0)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    build
        .stdin
        .take()
        .unwrap()
        .write_all(b"fn main() i64 {\n    42\n}\n")
        .unwrap();
    assert_success(&build.wait_with_output().unwrap());
    let out = Command::new(&binary.0).output().unwrap();
    assert_success(&out);
    assert_eq!(out.stdout, b"42\n");
}

#[test]
fn compound_patches_preserve_operators_and_distinguish_index_from_rhs() {
    let source = "fn main() i64 { mut a = buffer(2, 10); mut x = 1; x += 2; a[0] *= x; a[1] }\n";
    let src = Source::new(source);
    let rev = src.revision();
    let inspect = src.cli(&["inspect", "FILE"]);
    assert_success(&inspect);
    let listing = String::from_utf8(inspect.stdout).unwrap();
    for id in ["assign0.r", "set0.idx", "set0"] {
        assert!(listing.contains(&format!("expr main:{id} ")), "{listing}");
    }
    for id in ["set0.l", "set0.r", "set0.base"] {
        let id = format!("main:{id}");
        assert!(!listing.contains(&format!("expr {id} ")), "{listing}");
        let out = src.cli(&["patch", "FILE", &id, &rev, "1"]);
        assert!(assert_failure(&out).contains("unknown expression id"));
        assert!(out.stdout.is_empty());
    }

    let out = src.cli(&["patch", "FILE", "main:set0", &rev, "x + 1"]);
    assert_success(&out);
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        source.replace("*= x", "*= x + 1")
    );

    let batch = format!(
        r#"[
        {{"id":"main:assign0.r","rev":"{rev}","expr":"3"}},
        {{"id":"main:set0.idx","rev":"{rev}","expr":"1"}},
        {{"id":"main:set0","rev":"{rev}","expr":"x + 1"}}
    ]"#
    );
    let out = src.cli(&["patch", "FILE", "--batch", &batch]);
    assert_success(&out);
    let report = batch_json(&out);
    let preview = field(&report, "source").as_str().unwrap();
    assert_eq!(
        preview,
        source.replace("x += 2; a[0] *= x", "x += 3; a[1] *= x + 1")
    );
    assert_eq!(run_value(preview), "50\n");
    assert_eq!(fs::read_to_string(&src.0).unwrap(), source);
}
