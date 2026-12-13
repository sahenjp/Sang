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
            "sang-v2-aot-regressions-{}-{unique}-{}",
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

fn cli_command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_sangc"));
    command.arg("v2").current_dir(dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Output {
    cli_command(dir).args(args).output().unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_success(out: &Output) {
    assert!(out.status.success(), "{}", stderr(out));
}

fn run_binary(path: &Path) -> Output {
    Command::new(path).output().unwrap()
}

fn assert_backends_print(dir: &TempDir, source: &str, expected: &str) {
    dir.write("main.sg", source);
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert_success(&jit);
    assert_eq!(stdout(&jit), expected);

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"));
    assert_success(&aot);
    assert_eq!(stdout(&aot), expected);
}

fn assert_backends_runtime_error(dir: &TempDir, source: &str, message: &str) {
    dir.write("main.sg", source);
    let jit = cli(&dir.0, &["run", "main.sg"]);
    assert_eq!(jit.status.code(), Some(1));
    assert!(jit.stdout.is_empty());
    assert!(stderr(&jit).contains(message), "{}", stderr(&jit));

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"));
    assert_eq!(aot.status.code(), Some(1));
    assert!(aot.stdout.is_empty());
    assert!(stderr(&aot).contains(message), "{}", stderr(&aot));
}

fn entry_names(dir: &Path) -> Vec<String> {
    let mut names = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    names.sort();
    names
}

#[test]
fn mutable_reads_are_snapshotted_strictly_left_to_right() {
    for (source, expected) in [
        (
            r#"fn main() i64 {
  mut i = 1;
  i + if i == 1 { i = 3; 2 } else { 0 }
}
"#,
            "3\n",
        ),
        (
            r#"fn pair(left, right i64) i64 { left * 10 + right }
fn main() i64 {
  mut i = 1;
  pair(i, if i == 1 { i = 4; 2 } else { 0 })
}
"#,
            "12\n",
        ),
        (
            r#"fn main() i64 {
  mut start = 1;
  mut sum = 0;
  for i in start..(if start == 1 { start = 4; 3 } else { 0 }) {
    sum = sum + i;
  }
  sum
}
"#,
            "3\n",
        ),
        (
            r#"fn main() i64 {
  mut n = 2;
  mut a = buffer(n, if n == 2 { n = 5; 1 } else { 0 });
  len(a)
}
"#,
            "2\n",
        ),
        (
            r#"fn main() i64 {
  mut a = buffer(2, 0);
  a[1] = 8;
  mut i = 0;
  let observed = a[i] + if i == 0 { i = 1; 1 } else { 0 };
  i = 0;
  a[i] = if i == 0 { i = 1; 7 } else { 0 };
  observed * 100 + a[0] * 10 + a[1]
}
"#,
            "178\n",
        ),
    ] {
        let dir = TempDir::new();
        assert_backends_print(&dir, source, expected);
        drop(dir);
    }
}

#[test]
fn mutable_slice_base_is_snapshotted_before_index_evaluation() {
    let dir = TempDir::new();
    assert_backends_print(
        &dir,
        r#"fn pick(a, b [i64]) i64 {
  mut s = a;
  s[if 1 == 1 { s = b; 0 } else { 0 }]
}
fn main() i64 {
  mut left = buffer(1, 3);
  mut right = buffer(1, 4);
  pick(left, right)
}
"#,
        "3\n",
    );
}

#[test]
fn snapshot_errors_use_pre_mutation_values() {
    for (source, message) in [
        (
            r#"fn main() i64 {
  mut n = -1;
  mut a = buffer(n, if n == -1 { n = 1; 0 } else { 0 });
  len(a)
}
"#,
            "invalid buffer size",
        ),
        (
            r#"fn main() i64 {
  mut a = buffer(2, 0);
  mut i = 2;
  a[i] = if i == 2 { i = 0; 1 } else { 0 };
  0
}
"#,
            "index out of bounds",
        ),
    ] {
        let dir = TempDir::new();
        assert_backends_runtime_error(&dir, source, message);
    }
}

#[test]
fn at_prefixed_output_is_literal_not_a_compiler_response_file() {
    let dir = TempDir::new();
    dir.write("sample-name", "fn main() i64 { 42 }\n");
    let before = fs::read_to_string(dir.join("sample-name")).unwrap();

    let build = cli(&dir.0, &["build", "sample-name", "-o", "@sample-name"]);
    assert_success(&build);
    let output = dir.join("@sample-name");
    assert!(output.is_file());
    let run = run_binary(&output);
    assert_success(&run);
    assert_eq!(stdout(&run), "42\n");
    assert_eq!(fs::read_to_string(dir.join("sample-name")).unwrap(), before);
}

#[cfg(unix)]
#[test]
fn output_aliases_to_source_are_rejected() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new();
    dir.write("source.sg", "fn main() i64 { 1 }\n");
    let before = fs::read_to_string(dir.join("source.sg")).unwrap();
    symlink("source.sg", dir.join("symlink.sg")).unwrap();
    fs::hard_link(dir.join("source.sg"), dir.join("hardlink.sg")).unwrap();

    for output in ["./source.sg", "symlink.sg", "hardlink.sg"] {
        let build = cli(&dir.0, &["build", "source.sg", "-o", output]);
        assert_eq!(build.status.code(), Some(1), "{output}");
        assert!(
            stderr(&build).contains("overwrite source"),
            "{output}: {}",
            stderr(&build)
        );
        assert_eq!(fs::read_to_string(dir.join("source.sg")).unwrap(), before);
    }
}

#[cfg(unix)]
#[test]
fn linker_failure_preserves_existing_output_and_cleans_staging() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new();
    dir.write("source.sg", "fn main() i64 { 42 }\n");
    dir.write("program", "sentinel\n");
    let args_log = dir.join("cc-args");
    fs::write(&args_log, "").unwrap();
    let fakecc = dir.join("fakecc");
    fs::write(
        &fakecc,
        format!(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\nexit 1\n",
            args_log.display()
        ),
    )
    .unwrap();
    let mut permissions = fs::metadata(&fakecc).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&fakecc, permissions).unwrap();
    let before_entries = entry_names(&dir.0);

    let mut command = cli_command(&dir.0);
    command
        .args(["build", "source.sg", "-o", "program"])
        .env("CC", &fakecc);
    let build = command.output().unwrap();
    assert_eq!(build.status.code(), Some(1));
    assert!(
        stderr(&build).contains("native link failed"),
        "{}",
        stderr(&build)
    );
    assert_eq!(
        fs::read_to_string(dir.join("program")).unwrap(),
        "sentinel\n"
    );
    assert_eq!(entry_names(&dir.0), before_entries);

    let linker_args = fs::read_to_string(args_log).unwrap();
    let runtime_file = linker_args
        .lines()
        .find(|line| line.ends_with("/runtime.c"))
        .expect("runtime input argument");
    assert!(runtime_file.starts_with('/'), "{runtime_file}");
    let object_file = linker_args
        .lines()
        .find(|line| line.ends_with("/program.o"))
        .expect("object input argument");
    assert!(object_file.starts_with('/'), "{object_file}");
    assert!(
        linker_args
            .lines()
            .any(|line| line == "-DSANG_PRINT_RESULT=1"),
        "{linker_args}"
    );
    let output_position = linker_args
        .lines()
        .position(|line| line == "-o")
        .expect("-o argument");
    let staged_output = linker_args
        .lines()
        .nth(output_position + 1)
        .expect("linker output argument");
    assert!(staged_output.starts_with('/'), "{staged_output}");
    assert!(
        staged_output.contains("/.sangc-v2-build-"),
        "{staged_output}"
    );
}

#[cfg(unix)]
#[test]
fn build_links_a_native_object_without_program_generated_c() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new();
    dir.write(
        "source.sg",
        "extern \"C\" fn labs(x i64) i64\nfn main() i64 { labs(-42) }\n",
    );
    let capture = dir.join("capture");
    fs::create_dir(&capture).unwrap();
    let fakecc = dir.join("capturing-cc");
    fs::write(
        &fakecc,
        format!(
            r#"#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    *.o|*.c) cp "$arg" "{}/$(basename "$arg")" ;;
  esac
done
exit 1
"#,
            capture.display()
        ),
    )
    .unwrap();
    let mut permissions = fs::metadata(&fakecc).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&fakecc, permissions).unwrap();

    let build = cli_command(&dir.0)
        .args(["build", "source.sg", "-o", "program"])
        .env("CC", &fakecc)
        .output()
        .unwrap();
    assert_eq!(build.status.code(), Some(1));

    // The linked input must be a relocatable ELF object, not generated C.
    let object = fs::read(capture.join("program.o")).expect("emitted object file");
    assert_eq!(&object[..4], b"\x7fELF");
    let kind = u16::from_le_bytes([object[16], object[17]]);
    assert_eq!(kind, 1, "object file is not ET_REL");

    // The only C input is the fixed runtime, which names no Sang function.
    let runtime = fs::read_to_string(capture.join("runtime.c")).unwrap();
    assert!(runtime.contains("sangc_v2_rt_read_byte"), "{runtime}");
    assert!(!runtime.contains("labs"), "{runtime}");
    assert!(!runtime.contains("sang_v2_fn_main"), "{runtime}");
}

#[test]
fn successful_build_replaces_existing_output_and_cleans_staging() {
    let dir = TempDir::new();
    dir.write("source.sg", "fn main() i64 { 42 }\n");
    dir.write("program", "sentinel\n");
    let before_entries = entry_names(&dir.0);

    let build = cli(&dir.0, &["build", "source.sg", "-o", "program"]);
    assert_success(&build);
    assert_eq!(entry_names(&dir.0), before_entries);
    assert_ne!(fs::read(dir.join("program")).unwrap(), b"sentinel\n");
    let run = run_binary(&dir.join("program"));
    assert_success(&run);
    assert_eq!(stdout(&run), "42\n");
}

#[test]
fn indexed_stores_order_effects_and_bounds_checks() {
    for (op, success, trapped) in [("=", "IRB", "IR"), ("+=", "IRC", "I")] {
        let dir = TempDir::new();
        dir.write(
            "main.sg",
            &format!(
                r#"fn index() i64 {{ write_byte(73); arg(0) }}
fn main() i64 {{
    mut a = buffer(1, 1);
    a[index()] {op} if true {{ write_byte(82); a[0] = 10; 66 }} else {{ 0 }};
    write_byte(a[0])
}}
"#
            ),
        );
        assert_success(&cli(&dir.0, &["build", "main.sg", "-o", "program"]));
        for index in ["0", "-1", "1"] {
            for out in [
                cli(&dir.0, &["run", "main.sg", "--", index]),
                Command::new(dir.join("program"))
                    .arg(index)
                    .output()
                    .unwrap(),
            ] {
                if index == "0" {
                    assert_success(&out);
                    assert_eq!(stdout(&out), success, "{op}");
                } else {
                    assert_eq!(out.status.code(), Some(1));
                    assert!(stderr(&out).contains("index out of bounds"), "{out:?}");
                    assert_eq!(stdout(&out), trapped, "{op} at {index}");
                }
            }
        }
    }
}

#[test]
fn canonical_build_flag_order_preserves_validation_and_output() {
    let dir = TempDir::new();
    for args in [
        ["build", "--canonical", "main.sg", "-o", "program"],
        ["build", "main.sg", "--canonical", "-o", "program"],
        ["build", "main.sg", "-o", "program", "--canonical"],
    ] {
        dir.write("main.sg", "fn main() i64 { 42 }\n");
        let rejected = cli(&dir.0, &args);
        assert!(!rejected.status.success());
        assert!(
            stderr(&rejected).contains("source is not canonical"),
            "{rejected:?}"
        );
        assert!(!dir.join("program").exists());

        dir.write("main.sg", "fn main() i64 {\n    42\n}\n");
        assert_success(&cli(&dir.0, &args));
        let out = run_binary(&dir.join("program"));
        assert_success(&out);
        assert_eq!(stdout(&out), "42\n");
        fs::remove_file(dir.join("program")).unwrap();
    }
    // The positional input must precede the -o OUTPUT pair.
    let out = cli(
        &dir.0,
        &["build", "-o", "program", "main.sg", "--canonical"],
    );
    assert!(!out.status.success());
    assert!(stderr(&out).contains("usage:"), "{out:?}");
    assert!(!dir.join("program").exists());
}
