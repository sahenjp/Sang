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
    dir.write(
        "source.sg",
        "extern \"C\" fn sang_test_no_such_aot_symbol() i64\nfn main() i64 { sang_test_no_such_aot_symbol() }\n",
    );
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
        stderr(&build).contains("unresolved extern C symbol sang_test_no_such_aot_symbol"),
        "{}",
        stderr(&build)
    );
    assert_eq!(
        fs::read_to_string(dir.join("program")).unwrap(),
        "sentinel\n"
    );
    assert_eq!(entry_names(&dir.0), before_entries);
    // Even a failing compiler/linker named by CC must never be invoked.
    assert_eq!(fs::read_to_string(args_log).unwrap(), "");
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

    // CC names a linker that always fails. A successful build therefore proves
    // that no external compiler or linker was invoked.
    let build = cli_command(&dir.0)
        .args(["build", "source.sg", "-o", "program"])
        .env("CC", &fakecc)
        .output()
        .unwrap();
    assert_success(&build);
    assert_eq!(fs::read_dir(&capture).unwrap().count(), 0);

    // The output is a final statically linked ELF executable, not generated C
    // or a relocatable input to another linker.
    let executable = fs::read(dir.join("program")).expect("built executable");
    assert_eq!(&executable[..4], b"\x7fELF");
    let kind = u16::from_le_bytes([executable[16], executable[17]]);
    assert_eq!(kind, 2, "executable is not ET_EXEC");
    let run = run_binary(&dir.join("program"));
    assert_success(&run);
    assert_eq!(stdout(&run), "42\n");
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

fn elf_program_types(executable: &[u8]) -> Vec<u32> {
    let phoff = u64::from_le_bytes(executable[32..40].try_into().unwrap()) as usize;
    let entsize = u16::from_le_bytes(executable[54..56].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(executable[56..58].try_into().unwrap()) as usize;
    (0..count)
        .map(|index| {
            let at = phoff + index * entsize;
            u32::from_le_bytes(executable[at..at + 4].try_into().unwrap())
        })
        .collect()
}

fn pe_machine_and_subsystem(executable: &[u8]) -> (u16, u16) {
    assert_eq!(&executable[..2], b"MZ");
    let pe = u32::from_le_bytes(executable[0x3c..0x40].try_into().unwrap()) as usize;
    assert_eq!(&executable[pe..pe + 4], b"PE\0\0");
    let machine = u16::from_le_bytes(executable[pe + 4..pe + 6].try_into().unwrap());
    let optional = pe + 24;
    assert_eq!(
        u16::from_le_bytes(executable[optional..optional + 2].try_into().unwrap()),
        0x20b
    );
    let subsystem =
        u16::from_le_bytes(executable[optional + 68..optional + 70].try_into().unwrap());
    (machine, subsystem)
}

#[test]
fn exe_extension_and_explicit_target_select_pe() {
    let dir = TempDir::new();
    dir.write("main.sg", "fn main() i64 { 42 }\n");
    for (target_args, output) in [
        (Vec::new(), "inferred.exe"),
        (vec!["--target", "windows-x86_64"], "explicit-no-extension"),
        (vec!["--target=windows-x86_64"], "equals-no-extension"),
    ] {
        let mut args = vec!["build"];
        args.extend(target_args);
        args.extend(["main.sg", "-o", output]);
        let build = cli(&dir.0, &args);
        assert_success(&build);
        let executable = fs::read(dir.join(output)).unwrap();
        assert_eq!(pe_machine_and_subsystem(&executable), (0x8664, 3));
        assert!(executable
            .windows(b"kernel32.dll".len())
            .any(|window| window == b"kernel32.dll"));
    }

    let build = cli(
        &dir.0,
        &[
            "build",
            "--target",
            "linux-x86_64",
            "main.sg",
            "-o",
            "linux-override.exe",
        ],
    );
    assert_success(&build);
    let executable = fs::read(dir.join("linux-override.exe")).unwrap();
    assert_eq!(&executable[..4], b"\x7fELF");
    let run = run_binary(&dir.join("linux-override.exe"));
    assert_success(&run);
    assert_eq!(stdout(&run), "42\n");
}

#[test]
fn standalone_externs_cannot_bind_internal_symbols() {
    let dir = TempDir::new();
    for (name, output) in [
        ("sangc_v2_start", "program.exe"),
        ("__imp_GetCurrentProcessId", "program.exe"),
        ("GetLastError", "program.exe"),
        ("sangc_linux_entry", "program"),
        ("sang_v2_main", "program"),
    ] {
        let declaration = format!("extern \"C\" fn {name}() i64\n");
        for body in [
            format!("{name}()"),
            format!("if false {{ {name}() }} else {{ 42 }}"),
        ] {
            dir.write(
                "main.sg",
                &format!("{declaration}fn main() i64 {{ {body} }}\n"),
            );
            let out = cli(&dir.0, &["build", "main.sg", "-o", output]);
            assert_eq!(out.status.code(), Some(1), "{out:?}");
            assert!(
                stderr(&out).contains(&format!("unresolved extern C symbol {name}")),
                "{out:?}"
            );
            assert!(!dir.join(output).exists());
        }
        dir.write("main.sg", &format!("{declaration}fn main() i64 {{ 42 }}\n"));
        assert_success(&cli(&dir.0, &["build", "main.sg", "-o", output]));
        fs::remove_file(dir.join(output)).unwrap();
    }
}

#[test]
fn target_errors_respect_json_in_either_order() {
    let dir = TempDir::new();
    for (options, expected) in [
        (vec!["--target", "bogus"], "unsupported target bogus"),
        (vec!["--target=bogus"], "unsupported target bogus"),
        (vec!["--target"], "missing value for --target"),
        (vec!["--target="], "missing value for --target"),
    ] {
        for position in [0, options.len()] {
            let mut args = options.clone();
            args.insert(position, "--json");
            args.insert(0, "build");
            let out = cli(&dir.0, &args);
            assert_eq!(out.status.code(), Some(1));
            assert!(out.stderr.is_empty(), "{out:?}");
            assert!(stdout(&out).starts_with(r#"{"ok":false,"diagnostics":[{"severity":"error","#));
            assert!(
                stdout(&out).contains(&format!(r#""message":"{expected}""#)),
                "{out:?}"
            );
        }
    }
}

#[test]
fn top_level_help_includes_v2_target() {
    let out = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("--help")
        .output()
        .unwrap();
    assert_success(&out);
    assert!(stdout(&out).contains("--target linux-x86_64|windows-x86_64"));
}

#[test]
fn unsupported_target_and_windows_debug_are_rejected() {
    let dir = TempDir::new();
    dir.write("main.sg", "fn main() i64 { 42 }\n");
    let unsupported = cli(
        &dir.0,
        &[
            "build",
            "--target",
            "aarch64-linux",
            "main.sg",
            "-o",
            "program",
        ],
    );
    assert_eq!(unsupported.status.code(), Some(1));
    assert!(stderr(&unsupported).contains("unsupported target aarch64-linux"));
    assert!(!dir.join("program").exists());

    let debug = cli(
        &dir.0,
        &[
            "build",
            "-g",
            "--target",
            "windows-x86_64",
            "main.sg",
            "-o",
            "program.exe",
        ],
    );
    assert_eq!(debug.status.code(), Some(1));
    assert!(stderr(&debug).contains("DWARF debug info is not supported"));
    assert!(!dir.join("program.exe").exists());
}

#[cfg(unix)]
#[test]
fn windows_pe_outputs_run_under_wine_when_available() {
    if let Err(error) = Command::new("wine").arg("--version").output() {
        if error.kind() == std::io::ErrorKind::NotFound {
            return;
        }
        panic!("failed to start wine: {error}");
    }
    let dir = TempDir::new();
    dir.write(
        "args.sg",
        "fn main() i64 !io {\n    if str_eq(arg_at(1), \"42\") {\n        if str_eq(arg_at(2), \"a b🍎\") {\n            if str_eq(arg_at(3), \"--canonical\") { arg(0) + args_len() } else { -3 }\n        } else { -2 }\n    } else { -1 }\n}\n",
    );
    for (source, output) in [
        ("fn main() i64 { 42 }\n", "answer.exe"),
        (include_str!("../examples/v2/dot_product.sg"), "dot.exe"),
        (include_str!("../examples/v2/cat_bytes.sg"), "cat.exe"),
    ] {
        dir.write("main.sg", source);
        let build = cli(&dir.0, &["build", "main.sg", "-o", output]);
        assert_success(&build);
    }
    let build = cli(&dir.0, &["build", "args.sg", "-o", "args.exe"]);
    assert_success(&build);
    let prefix = dir.join("wine-prefix");
    let wine = |program: &str, args: &[&str]| {
        Command::new("wine")
            .current_dir(&dir.0)
            .arg(program)
            .args(args)
            .env("WINEPREFIX", &prefix)
            .env("WINEDEBUG", "-all")
            .output()
            .unwrap()
    };
    let answer = wine("answer.exe", &[]);
    assert_success(&answer);
    assert_eq!(stdout(&answer), "42\n");
    let dot = wine("dot.exe", &["10"]);
    assert_success(&dot);
    assert_eq!(stdout(&dot), "285\n");
    let args = wine("args.exe", &["42", "a b🍎", "--canonical"]);
    assert_success(&args);
    assert_eq!(stdout(&args), "46\n");
    let pipe = wine("cmd", &["/c", "echo abc|cat.exe"]);
    assert_success(&pipe);
    assert_eq!(pipe.stdout, b"abc\r\n");
}

#[cfg(unix)]
#[test]
fn build_does_not_need_path_or_cc() {
    let dir = TempDir::new();
    dir.write("main.sg", "fn main() i64 { 42 }\n");
    for output in ["linux", "windows.exe"] {
        let build = cli_command(&dir.0)
            .args(["build", "main.sg", "-o", output])
            .env("PATH", "")
            .env("CC", "/nonexistent")
            .output()
            .unwrap();
        assert_success(&build);
    }
    let linux = fs::read(dir.join("linux")).unwrap();
    assert_eq!(&linux[..4], b"\x7fELF");
    let types = elf_program_types(&linux);
    assert!(types.contains(&1));
    assert!(types.contains(&0x6474_e551));
    assert!(!types.contains(&2));
    assert!(!types.contains(&3));
    let run = run_binary(&dir.join("linux"));
    assert_success(&run);
    assert_eq!(stdout(&run), "42\n");
    let windows = fs::read(dir.join("windows.exe")).unwrap();
    assert_eq!(pe_machine_and_subsystem(&windows), (0x8664, 3));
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
