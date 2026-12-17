use sangc::v2::{hir, json, mir, syntax};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sang-v2-spec-regressions-{}-{unique}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, contents: &str) {
        fs::write(self.join(name), contents).unwrap();
    }
}

impl Drop for TempDir {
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

fn run_binary(path: &Path, args: &[&str]) -> Output {
    Command::new(path).args(args).output().unwrap()
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "expected success, got {:?}: {}",
        out.status.code(),
        stderr_str(out)
    );
}

fn assert_backends_print_args(dir: &TempDir, source: &str, args: &[&str], expected: &[u8]) {
    dir.write("main.sg", source);
    let mut jit_args = vec!["run", "main.sg"];
    if !args.is_empty() {
        jit_args.push("--");
        jit_args.extend_from_slice(args);
    }
    let jit = cli(&dir.0, &jit_args);
    assert_success(&jit);
    assert_eq!(jit.stdout, expected, "JIT stdout mismatch");

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"), args);
    assert_success(&aot);
    assert_eq!(aot.stdout, expected, "AOT stdout mismatch");
}

fn assert_backends_trap_args(
    dir: &TempDir,
    source: &str,
    args: &[&str],
    expected_stdout: &[u8],
    expected_diagnostic: &str,
) {
    dir.write("main.sg", source);
    let mut jit_args = vec!["run", "main.sg"];
    if !args.is_empty() {
        jit_args.push("--");
        jit_args.extend_from_slice(args);
    }
    let jit = cli(&dir.0, &jit_args);
    assert_eq!(jit.status.code(), Some(1), "JIT should trap");
    assert_eq!(jit.stdout, expected_stdout, "JIT stdout before trap");
    assert!(
        stderr_str(&jit).contains(expected_diagnostic),
        "JIT stderr: {}",
        stderr_str(&jit)
    );

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"), args);
    assert_eq!(aot.status.code(), Some(1), "AOT should trap");
    assert_eq!(aot.stdout, expected_stdout, "AOT stdout before trap");
    assert!(
        stderr_str(&aot).contains(expected_diagnostic),
        "AOT stderr: {}",
        stderr_str(&aot)
    );
}

fn assert_unfused_reduce(source: &str) {
    let parsed = syntax::parse(source).unwrap();
    let program = mir::build(&hir::lower(&parsed.program).unwrap()).unwrap();
    let main = program.functions.iter().find(|f| f.name == "main").unwrap();
    let instructions = main.blocks.iter().flat_map(|block| &block.instructions);
    assert!(
        instructions
            .clone()
            .any(|inst| matches!(inst, mir::MirInst::BufferStore { .. })),
        "expected unfused BufferStore in main"
    );
    assert!(
        instructions.clone().any(
            |inst| matches!(inst, mir::MirInst::Call { function, .. } if function == "reduce")
        ),
        "expected unfused Call to reduce in main"
    );
}

fn inspect_revision(dir: &TempDir, file: &str) -> (String, String) {
    let out = cli(&dir.0, &["inspect", file]);
    assert_success(&out);
    let listing = stdout_str(&out);
    let rev = listing
        .lines()
        .find_map(|line| line.strip_prefix("revision: "))
        .unwrap()
        .to_owned();
    (rev, listing)
}

// --- AOT & JIT indexed assignment evaluation order & traps ------------------

#[test]
fn aot_indexed_compound_checks_bounds_before_rhs_effects() {
    let source = r#"fn index() i64 {
    write_byte(73);
    arg(0)
}

fn rhs() i64 {
    write_byte(82);
    2
}

fn main() i64 {
    mut b = buffer(1, 40);
    b[index()] += rhs();
    write_byte(b[0])
}
"#;
    let dir = TempDir::new();
    // Valid index runs index() once, then rhs(), then writes 42 ('*').
    assert_backends_print_args(&dir, source, &["0"], b"IR*");
    // Out-of-bounds indices (both >= len and negative) trap before rhs() runs.
    assert_backends_trap_args(&dir, source, &["3"], b"I", "index out of bounds");
    assert_backends_trap_args(&dir, source, &["-1"], b"I", "index out of bounds");
}

#[test]
fn aot_indexed_plain_assign_runs_rhs_before_bounds_check_and_rhs_trap_wins() {
    let source = r#"fn index() i64 {
    write_byte(73);
    arg(0)
}

fn rhs() i64 {
    write_byte(82);
    10 / arg(1)
}

fn main() i64 {
    mut b = buffer(1, 0);
    b[index()] = rhs();
    write_byte(65 + b[0])
}
"#;
    let dir = TempDir::new();
    // Out-of-bounds plain assignment still runs rhs() before trapping on bounds.
    assert_backends_trap_args(&dir, source, &["3", "2"], b"IR", "index out of bounds");
    // When both index is out of bounds and rhs() traps, the rhs() trap wins.
    assert_backends_trap_args(&dir, source, &["3", "0"], b"IR", "division by zero");
}

#[test]
fn aot_indexed_compound_uses_saved_element_and_index_when_rhs_mutates_both() {
    let source = r#"fn main() i64 {
    mut b = buffer(2, 10);
    mut i = 0;
    b[i] += if i == 0 {
        b[0] = 99;
        i = 1;
        5
    } else {
        0
    };
    b[0] * 1000 + b[1] * 10 + i
}
"#;
    let dir = TempDir::new();
    // Saved old element is 10 and saved index is 0; result 15 overwrites 99 at b[0].
    assert_backends_print_args(&dir, source, &[], b"15101\n");
}

#[test]
fn aot_indexed_compound_div_and_rem_traps_and_bounds_precedence() {
    for op in ["/=", "%="] {
        let source = format!(
            "fn main() i64 {{\n    mut b = buffer(1, -9223372036854775808);\n    b[arg(0)] {op} arg(1);\n    b[0]\n}}\n"
        );
        let dir = TempDir::new();
        assert_backends_trap_args(&dir, &source, &["0", "0"], b"", "division by zero");
        assert_backends_trap_args(
            &dir,
            &source,
            &["0", "-1"],
            b"",
            "integer division overflow",
        );
        // Bounds check runs before RHS/division, so OOB beats division by zero and overflow.
        assert_backends_trap_args(&dir, &source, &["1", "0"], b"", "index out of bounds");
        assert_backends_trap_args(&dir, &source, &["-1", "-1"], b"", "index out of bounds");
    }
}

// --- Mixed loop fusion rejection -------------------------------------------

#[test]
fn mixed_fusion_rejects_compound_stores_in_any_position_and_preserves_traps() {
    // Compound store first, plain store second.
    let compound_first = r#"fn reduce(a, b [i64]) i64 {
    mut s = 0;
    for j in 0..len(a) {
        s = s + a[j] + b[j];
    }
    s
}

fn main() i64 {
    let n = arg(0);
    mut x = buffer(n, 4);
    mut y = buffer(n, 99);
    for i in 0..n {
        x[i] *= i + 2;
        y[i] = i * 3;
    }
    reduce(x, y)
}
"#;
    assert_unfused_reduce(compound_first);
    // n = 3: x = [8, 12, 16] (sum 36), y = [0, 3, 6] (sum 9) => 45
    assert_backends_print_args(&TempDir::new(), compound_first, &["3"], b"45\n");

    // Three buffers: plain, compound in middle, plain.
    let compound_middle = r#"fn reduce(a, b, c [i64]) i64 {
    mut s = 0;
    for j in 0..len(a) {
        s = s + a[j] + b[j] + c[j];
    }
    s
}

fn main() i64 {
    let n = arg(0);
    mut a = buffer(n, 0);
    mut b = buffer(n, 10);
    mut c = buffer(n, 0);
    for i in 0..n {
        a[i] = i;
        b[i] -= i + 1;
        c[i] = i * 2;
    }
    reduce(a, b, c)
}
"#;
    assert_unfused_reduce(compound_middle);
    // n = 3: a = [0,1,2] (3), b = [9,8,7] (24), c = [0,2,4] (6) => 33
    assert_backends_print_args(&TempDir::new(), compound_middle, &["3"], b"33\n");

    // Mixed plain + trapping compound remainder store must not fuse and must trap.
    let mixed_trap = r#"fn reduce(a, b [i64]) i64 {
    mut s = 0;
    for j in 0..len(a) {
        s = s + a[j] + b[j];
    }
    s
}

fn main() i64 {
    let n = arg(0);
    mut x = buffer(n, 0);
    mut y = buffer(n, 10);
    for i in 0..n {
        x[i] = i + 1;
        y[i] %= i;
    }
    reduce(x, y)
}
"#;
    assert_unfused_reduce(mixed_trap);
    assert_backends_trap_args(&TempDir::new(), mixed_trap, &["3"], b"", "division by zero");
}

// --- CLI build flag ordering -----------------------------------------------

#[test]
fn build_accepts_canonical_debug_json_and_target_flags_in_any_order() {
    let dir = TempDir::new();
    let canonical_src = "fn main() i64 {\n    42\n}\n";
    dir.write("main.sg", canonical_src);

    let cases: &[(&str, &[&str], bool)] = &[
        (
            "b1",
            &["build", "--canonical", "main.sg", "-o", "b1"],
            false,
        ),
        (
            "b2",
            &["build", "main.sg", "--canonical", "-o", "b2"],
            false,
        ),
        (
            "b3",
            &["build", "main.sg", "-o", "b3", "--canonical"],
            false,
        ),
        (
            "b4",
            &["build", "-g", "--canonical", "main.sg", "-o", "b4"],
            false,
        ),
        (
            "b5",
            &["build", "main.sg", "-o", "b5", "-g", "--canonical"],
            false,
        ),
        (
            "b6",
            &[
                "build",
                "--json",
                "main.sg",
                "--debug",
                "-o",
                "b6",
                "--target",
                "linux-x86_64",
            ],
            true,
        ),
        (
            "b7",
            &[
                "build",
                "--target=linux-x86_64",
                "main.sg",
                "-o",
                "b7",
                "--json",
                "-g",
            ],
            true,
        ),
    ];

    for (bin, args, expect_json) in cases {
        let out = cli(&dir.0, args);
        assert_success(&out);
        if *expect_json {
            let parsed = json::parse(&stdout_str(&out)).unwrap();
            assert_eq!(parsed.get("ok"), Some(&json::Json::Bool(true)));
        }
        let run = run_binary(&dir.join(bin), &[]);
        assert_success(&run);
        assert_eq!(run.stdout, b"42\n", "binary {bin} failed");
    }

    // Non-canonical source is rejected regardless of --canonical position.
    dir.write("messy.sg", "fn main()i64{42}\n");
    for args in [
        &["build", "--canonical", "messy.sg", "-o", "m1"][..],
        &["build", "messy.sg", "--canonical", "-o", "m2"],
        &["build", "messy.sg", "-o", "m3", "--canonical"],
    ] {
        let out = cli(&dir.0, args);
        assert!(!out.status.success(), "{args:?} should fail");
        assert!(
            stderr_str(&out).contains("not canonical"),
            "{args:?}: {}",
            stderr_str(&out)
        );
    }

    // -o OUTPUT must follow FILE; placing -o before FILE is rejected.
    let bad = cli(&dir.0, &["build", "-o", "bad", "main.sg"]);
    assert!(!bad.status.success());
    assert!(stderr_str(&bad).contains("usage:"), "{}", stderr_str(&bad));
}

// --- Compound structural patching surface ----------------------------------

#[test]
fn compound_struct_field_hides_synthetic_target_and_field_reads() {
    let source = "struct Pair {\n    x i64,\n    y i64,\n}\n\nfn main() i64 {\n    mut p = Pair { x: 1, y: 2 };\n    p.x += 10 * 2;\n    p.x + p.y\n}\n";
    let dir = TempDir::new();
    dir.write("main.sg", source);
    let (rev, listing) = inspect_revision(&dir, "main.sg");

    for expected in ["main:assign0.r", "main:assign0.r.l", "main:assign0.r.r"] {
        assert!(
            listing.contains(&format!("expr {expected} ")),
            "missing {expected} in:\n{listing}"
        );
    }
    for hidden in ["main:assign0", "main:assign0.l", "main:assign0.l.0"] {
        assert!(
            !listing.contains(&format!("expr {hidden} ")),
            "unexpected hidden id {hidden} in:\n{listing}"
        );
        let single = cli(&dir.0, &["patch", "main.sg", hidden, &rev, "5"]);
        assert!(!single.status.success());
        assert!(stderr_str(&single).contains("unknown expression id"));
        assert!(single.stdout.is_empty());

        let batch = format!(
            r#"[{{"id":"main:tail.r","rev":"{rev}","expr":"p.y"}},{{"id":"{hidden}","rev":"{rev}","expr":"5"}}]"#
        );
        let out = cli(&dir.0, &["patch", "main.sg", "--batch", &batch]);
        assert!(!out.status.success());
        let report = json::parse(&stdout_str(&out)).unwrap();
        assert_eq!(report.get("ok"), Some(&json::Json::Bool(false)));
        assert_eq!(fs::read_to_string(dir.join("main.sg")).unwrap(), source);
    }

    // Patching a subexpression inside the RHS preserves `p.x +=` and adds precedence parens.
    let patched = cli(
        &dir.0,
        &["patch", "main.sg", "main:assign0.r.l", &rev, "3 + 4"],
    );
    assert_success(&patched);
    let preview = stdout_str(&patched);
    assert!(preview.contains("p.x += (3 + 4) * 2;"), "{preview}");
    dir.write("patched.sg", &preview);
    let run = cli(&dir.0, &["run", "patched.sg"]);
    assert_success(&run);
    // p.x = 1 + 14 = 15; p.x + p.y = 17
    assert_eq!(run.stdout, b"17\n");
}

#[test]
fn compound_indexed_subexpressions_and_handler_capture_hiding() {
    // 1) Indexed compound assignment with binary index and binary RHS.
    let indexed_source =
        "fn main() i64 {\n    mut a = buffer(2, 24);\n    let i = 0;\n    let x = 2;\n    let y = 3;\n    a[i + 1] /= x * y;\n    a[1]\n}\n";
    let dir = TempDir::new();
    dir.write("indexed.sg", indexed_source);
    let (rev, listing) = inspect_revision(&dir, "indexed.sg");
    for expected in [
        "main:set0.idx",
        "main:set0.idx.l",
        "main:set0.idx.r",
        "main:set0",
        "main:set0.l",
        "main:set0.r",
    ] {
        assert!(
            listing.contains(&format!("expr {expected} ")),
            "missing {expected} in:\n{listing}"
        );
    }
    let bad = cli(
        &dir.0,
        &["patch", "indexed.sg", "main:set0.base", &rev, "a"],
    );
    assert!(!bad.status.success());
    assert!(stderr_str(&bad).contains("unknown expression id"));

    let patched = cli(
        &dir.0,
        &["patch", "indexed.sg", "main:set0.r", &rev, "y + 1"],
    );
    assert_success(&patched);
    let preview = stdout_str(&patched);
    assert!(preview.contains("a[i + 1] /= x * (y + 1);"), "{preview}");
    dir.write("indexed_patched.sg", &preview);
    let run = cli(&dir.0, &["run", "indexed_patched.sg"]);
    assert_success(&run);
    // 24 / (2 * 4) = 3
    assert_eq!(run.stdout, b"3\n");

    // 2) Captured handler binding compound update (FrameStore) hides target read.
    let handler_source = r#"effect Counter {
    op add(v i64) i64
}

fn main() i64 {
    mut total = 10;
    handle {
        perform Counter::add(5);
        perform Counter::add(7)
    } with {
        Counter::add(v) => {
            total += v * 2;
            resume(total)
        }
    }
}
"#;
    dir.write("handler.sg", handler_source);
    let (hrev, hlisting) = inspect_revision(&dir, "handler.sg");
    let rhs_id = hlisting
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix("expr ")?;
            let id = rest.split_whitespace().next()?;
            id.ends_with(".assign0.r").then(|| id.to_owned())
        })
        .unwrap_or_else(|| panic!("expected .assign0.r in handler inspect:\n{hlisting}"));
    let prefix = rhs_id.strip_suffix(".r").unwrap();
    for hidden in [prefix.to_owned(), format!("{prefix}.l")] {
        assert!(
            !hlisting.contains(&format!("expr {hidden} ")),
            "handler target read {hidden} should be hidden:\n{hlisting}"
        );
        let out = cli(&dir.0, &["patch", "handler.sg", &hidden, &hrev, "0"]);
        assert!(!out.status.success());
        assert!(stderr_str(&out).contains("unknown expression id"));
    }

    let hpatched = cli(&dir.0, &["patch", "handler.sg", &rhs_id, &hrev, "v * 3"]);
    assert_success(&hpatched);
    let hpreview = stdout_str(&hpatched);
    assert!(hpreview.contains("total += v * 3;"), "{hpreview}");
    dir.write("handler_patched.sg", &hpreview);
    let hrun = cli(&dir.0, &["run", "handler_patched.sg"]);
    assert_success(&hrun);
    // 10 + 5*3 + 7*3 = 46
    assert_eq!(hrun.stdout, b"46\n");
}
