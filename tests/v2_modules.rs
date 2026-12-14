use sangc::v2::{cli, edit::revision, syntax};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Project(PathBuf);

impl Project {
    fn new(files: &[(&str, &str)]) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-modules-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let project = Self(dir);
        for (name, source) in files {
            let path = project.0.join("src").join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, source).unwrap();
        }
        project
    }

    fn cli(&self, command: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&self.0)
            .args(["v2", command, "src/main.sg"])
            .args(args)
            .output()
            .unwrap()
    }

    fn both(&self) {
        assert_eq!(success(self.cli("check", &[])), "");
        assert_eq!(success(self.cli("run", &[])), "42\n");
        success(self.cli("build", &["-o", "program"]));
        let out = Command::new(self.0.join("program")).output().unwrap();
        assert_eq!(success(out), "42\n");
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn failure(out: Output, expected: &str) {
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains(expected), "{stderr}");
}

#[test]
fn example_runs_in_jit_and_aot_from_another_directory() {
    Project::new(&[
        ("main.sg", include_str!("../examples/v2/modules/main.sg")),
        ("math.sg", include_str!("../examples/v2/modules/math.sg")),
    ])
    .both();
}

#[test]
fn imported_bool_recursion_and_unused_byte_writer_preserve_main_output() {
    Project::new(&[
        (
            "main.sg",
            r#"import "lib.sg"
fn main() i64 { if toggle(yes(), 4) { 42 } else { 0 } }"#,
        ),
        (
            "lib.sg",
            r#"fn yes() bool { true }
fn toggle(flag bool, n i64) bool {
    if n == 0 { flag } else { toggle(flag == false, n - 1) }
}
fn unused() i64 { write_byte(65) }"#,
        ),
    ])
    .both();
}

#[test]
fn diamond_links_shared_types_functions_and_externs_once() {
    Project::new(&[
        (
            "main.sg",
            r#"import "lib/left.sg"
import "right.sg"
fn main() i64 { left() + right() }"#,
        ),
        (
            "lib/left.sg",
            r#"import "../shared.sg"
fn left() i64 { value(Number::Some(Point { x: -20 })) }"#,
        ),
        (
            "right.sg",
            r#"import "./shared.sg"
import "shared.sg"
fn right() i64 { value(Number::Some(Point { x: 22 })) }"#,
        ),
        (
            "shared.sg",
            r#"import "types.sg"
extern "C" fn labs(x i64) i64
fn value(n Number) i64 { match n { Number::Some(p) => labs(p.x) } }"#,
        ),
        (
            "types.sg",
            "enum Number { Some(Point) }\nstruct Point { x i64 }",
        ),
    ])
    .both();
}

#[test]
fn missing_dependency_names_the_importer_and_path() {
    let project = Project::new(&[
        ("main.sg", "import \"lib.sg\"\nfn main() i64 { 0 }"),
        ("lib.sg", "// dependencies\nimport \"missing.sg\""),
    ]);
    failure(
        project.cli("check", &[]),
        "lib.sg:2:8: cannot load module \"missing.sg\"",
    );
}

#[test]
fn cycles_are_compile_errors_including_aliases_of_the_entry() {
    let project = Project::new(&[
        ("main.sg", "import \"lib/a.sg\"\nfn main() i64 { 0 }"),
        ("lib/a.sg", "import \"../main.sg\""),
    ]);
    failure(
        project.cli("build", &["-o", "program"]),
        "a.sg:1:8: circular import: src/main.sg -> ",
    );
    assert!(!project.0.join("program").exists());
    let project = Project::new(&[
        ("main.sg", "import \"a.sg\"\nfn main() i64 { 0 }"),
        ("a.sg", "import \"b.sg\""),
        ("b.sg", "import \"a.sg\""),
    ]);
    failure(project.cli("run", &[]), "b.sg:1:8: circular import:");
}

#[test]
fn duplicate_definitions_are_rejected_at_their_own_location() {
    for (first, second, message) in [
        (
            "fn f() i64 { 1 }",
            "fn f() i64 { 2 }",
            "duplicate function f",
        ),
        (
            "extern \"C\" fn f() i64",
            "fn f() i64 { 2 }",
            "duplicate function f",
        ),
        ("struct X {}", "enum X { Y }", "duplicate enum X"),
    ] {
        let main = format!("import \"other.sg\"\n{first}\nfn main() i64 {{ 0 }}");
        let project = Project::new(&[("main.sg", &main), ("other.sg", second)]);
        let out = project.cli("check", &[]);
        assert!(String::from_utf8_lossy(&out.stderr).contains("other.sg:1:"));
        failure(out, message);
    }
}

#[test]
fn diagnostics_use_local_offsets_in_imported_files() {
    for (lib, expected) in [
        (
            "# 🍎\nfn f() i64 { missing }",
            "lib.sg:2:14: unknown variable missing",
        ),
        ("# 🍎\nfn ()", "lib.sg:2:4: expected identifier"),
    ] {
        let project = Project::new(&[
            ("main.sg", "import \"lib.sg\"\nfn main() i64 { 0 }"),
            ("lib.sg", lib),
        ]);
        failure(project.cli("check", &[]), expected);
    }
}

#[test]
fn build_cannot_overwrite_an_imported_source() {
    let lib = "fn f() i64 { 42 }";
    let project = Project::new(&[
        ("main.sg", "import \"lib.sg\"\nfn main() i64 { f() }"),
        ("lib.sg", lib),
    ]);
    failure(
        project.cli("build", &["-o", "src/lib.sg"]),
        "output would overwrite source",
    );
    assert_eq!(
        fs::read_to_string(project.0.join("src/lib.sg")).unwrap(),
        lib
    );
}

#[test]
fn editing_resolves_imports_but_only_exposes_the_entry_source() {
    let main = "import\"math.sg\"; // math\nfn main()i64{double(21)}";
    let project = Project::new(&[
        ("main.sg", main),
        ("math.sg", "fn double(x i64) i64 { x * 2 }"),
    ]);
    assert_eq!(syntax::parse(main).unwrap().cst.source_text(), main);
    assert!(cli::analyze(main)
        .err()
        .unwrap()
        .message
        .contains("source file path"));
    let formatted = success(project.cli("fmt", &[]));
    assert!(formatted.starts_with("import \"math.sg\" // math\nfn main()"));
    assert!(!formatted.contains("fn double"));
    let inspect = success(project.cli("inspect", &[]));
    assert!(inspect.contains("main:tail"));
    assert!(!inspect.contains("double:tail"));
    let rev = inspect
        .lines()
        .next()
        .unwrap()
        .strip_prefix("revision: ")
        .unwrap();
    failure(
        project.cli("patch", &["main:tail", &revision(main), "0"]),
        "stale revision",
    );
    let patched = success(project.cli("patch", &["main:tail", rev, "double(22)"]));
    assert_eq!(patched, main.replace("21", "22"));
    let invalid = project.cli("patch", &["main:tail", rev, "missing"]);
    assert_eq!(
        String::from_utf8_lossy(&invalid.stderr)
            .matches("main.sg")
            .count(),
        1
    );
    failure(invalid, "unknown variable missing");
    failure(
        project.cli("patch", &["double:tail", rev, "1"]),
        "imported module",
    );
}
