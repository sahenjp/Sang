//! Check linked addresses independently of the compiler's DWARF writer.
#![cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    target_endian = "little"
))]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sang-debug-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn locations(binary: &Path, symbol: &str) -> String {
    let symbols = stdout(Command::new("nm").arg("-S").arg(binary));
    let mut fields = symbols
        .lines()
        .find(|line| line.split_whitespace().last() == Some(symbol))
        .unwrap()
        .split_whitespace();
    let start = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
    let size = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
    assert!(start > 0 && size > 0);
    stdout(
        Command::new("addr2line")
            .arg("-e")
            .arg(binary)
            .args((start..start + size).map(|a| format!("{a:x}"))),
    )
}

#[test]
fn linked_statement_lines_and_imports_are_opt_in() {
    let temp = Temp::new();
    let source = temp.0.join("entry.sg");
    fs::write(&source,"import \"helper.sg\"\nfn main() i64 {\n    write_byte(65);\n    helper();\n    write_byte(67)\n}\n").unwrap();
    fs::write(
        temp.0.join("helper.sg"),
        "fn helper() i64 {\n    write_byte(66)\n}\n",
    )
    .unwrap();
    let binary = temp.0.join("app");
    let can_resolve = ["nm", "addr2line"].iter().all(|tool| {
        !matches!(Command::new(tool).arg("--version").output(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
    });
    for flag in [None, Some("-g"), Some("--debug")] {
        stdout(
            Command::new(env!("CARGO_BIN_EXE_sangc"))
                .args(["v2", "build"])
                .args(flag)
                .arg(&source)
                .arg("-o")
                .arg(&binary),
        );
        assert_eq!(stdout(&mut Command::new(&binary)), "ABC");
        if !can_resolve {
            continue;
        }
        let main = locations(&binary, "sang_v2_main");
        if flag.is_none() {
            assert!(!main.contains("entry.sg:"), "{main}");
            continue;
        }
        for line in [3, 4, 5] {
            assert!(
                main.lines()
                    .any(|s| s.ends_with(&format!("entry.sg:{line}"))),
                "{main}"
            );
        }
        let helper = locations(&binary, "sang_v2_fn_helper");
        assert!(
            helper.lines().any(|s| s.ends_with("helper.sg:2")),
            "{helper}"
        );
    }
}

#[test]
fn output_name_can_match_a_debug_flag() {
    let temp = Temp::new();
    fs::write(temp.0.join("app.sg"), "fn main() i64 { 42 }\n").unwrap();
    for name in ["-g", "--debug"] {
        stdout(
            Command::new(env!("CARGO_BIN_EXE_sangc"))
                .current_dir(&temp.0)
                .args(["v2", "build", "app.sg", "-o", name]),
        );
        assert_eq!(stdout(&mut Command::new(temp.0.join(name))), "42\n");
    }
}

#[test]
fn gdb_stops_at_statement_line() {
    if let Err(error) = Command::new("gdb").arg("--version").output() {
        if error.kind() == std::io::ErrorKind::NotFound {
            eprintln!("skipping breakpoint check because GDB is unavailable");
            return;
        }
        panic!("failed to start GDB: {error}");
    }
    let temp = Temp::new();
    let binary = temp.0.join("higher_order");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "-g", "examples/v2/higher_order.sg", "-o"])
            .arg(&binary),
    );
    let output = stdout(
        Command::new("gdb")
            .env("LC_ALL", "C")
            .args([
                "-nx",
                "-batch",
                "-iex",
                "set debuginfod enabled off",
                "-ex",
                "break higher_order.sg:9",
                "-ex",
                "run",
            ])
            .arg(&binary),
    );
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("Breakpoint 1,") && line.ends_with("higher_order.sg:9")),
        "{output}"
    );
}

#[test]
fn debug_build_preserves_buffer_cleanup() {
    let temp = Temp::new();
    let binary = temp.0.join("dot");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "examples/v2/dot_product.sg", "--debug", "-o"])
            .arg(&binary),
    );
    assert_eq!(stdout(Command::new(binary).arg("10")), "285\n");
}
