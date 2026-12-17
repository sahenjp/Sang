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

fn symbol_span(binary: &Path, symbol: &str) -> (u64, u64) {
    let symbols = stdout(Command::new("nm").arg("-S").arg(binary));
    let mut fields = symbols
        .lines()
        .find(|line| line.split_whitespace().last() == Some(symbol))
        .unwrap()
        .split_whitespace();
    let start = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
    let size = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
    assert!(start > 0 && size > 0);
    (start, size)
}

fn location_at(binary: &Path, address: u64) -> String {
    stdout(
        Command::new("addr2line")
            .arg("-e")
            .arg(binary)
            .arg(format!("{address:x}")),
    )
    .trim_end()
    .to_owned()
}

fn locations(binary: &Path, symbol: &str) -> String {
    let (start, size) = symbol_span(binary, symbol);
    stdout(
        Command::new("addr2line")
            .arg("-e")
            .arg(binary)
            .args((start..start + size).map(|a| format!("{a:x}"))),
    )
}

const DIV_SOURCE: &str = "fn main() i64 {\n    mut sum = 0;\n    let d = 3;\n    for i in 1..10 {\n        sum = sum + 100 / d;\n    }\n    sum\n}\n";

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
fn gdb_stops_at_constant_binding_in_hot_code() {
    if let Err(error) = Command::new("gdb").arg("--version").output() {
        if error.kind() == std::io::ErrorKind::NotFound {
            eprintln!("skipping breakpoint check because GDB is unavailable");
            return;
        }
        panic!("failed to start GDB: {error}");
    }
    let temp = Temp::new();
    let source = temp.0.join("div.sg");
    fs::write(&source, DIV_SOURCE).unwrap();
    let binary = temp.0.join("div");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "-g"])
            .arg(&source)
            .arg("-o")
            .arg(&binary),
    );
    assert_eq!(stdout(&mut Command::new(&binary)), "297\n");
    let output = stdout(
        Command::new("gdb")
            .env("LC_ALL", "C")
            .args([
                "-nx",
                "-batch",
                "-iex",
                "set debuginfod enabled off",
                "-ex",
                "break div.sg:3",
                "-ex",
                "run",
            ])
            .arg(&binary),
    );
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("Breakpoint 1,") && line.ends_with("div.sg:3")),
        "{output}"
    );
    assert!(
        !output.contains("exited normally"),
        "breakpoint must be reached before normal exit: {output}"
    );
}

#[test]
fn unmapped_edges_and_pool_tail_have_no_source_line() {
    let temp = Temp::new();
    let source = temp.0.join("div.sg");
    fs::write(&source, DIV_SOURCE).unwrap();
    let binary = temp.0.join("div");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "-g"])
            .arg(&source)
            .arg("-o")
            .arg(&binary),
    );
    let (start, size) = symbol_span(&binary, "sang_v2_main");
    let end = start + size;
    for address in [start, start + 1, end - 1] {
        assert!(
            location_at(&binary, address).starts_with("??"),
            "{address:#x} must not have an invented source line"
        );
    }
    let all = locations(&binary, "sang_v2_main");
    for line in [3, 5] {
        assert!(
            all.lines().any(|s| s.ends_with(&format!("div.sg:{line}"))),
            "{all}"
        );
    }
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

const VARS_SOURCE: &str = "\
struct Pair {
    x i64,
    y i64,
}

fn compute(a i64, scale f64, flag bool) i64 {
    let doubled = a * 2;
    mut acc = doubled;
    let ratio = scale + 0.5;
    let p = Pair { x: a, y: doubled };
    for i in 1..4 {
        acc = acc + i;
    }
    let out = if flag { acc + p.x } else { acc };
    out
}

fn main() i64 {
    compute(10, 1.25, true)
}
";

#[test]
fn dwarf_info_contains_params_locals_types_and_locations() {
    if let Err(error) = Command::new("readelf").arg("--version").output() {
        if error.kind() == std::io::ErrorKind::NotFound {
            eprintln!("skipping DWARF dump check because readelf is unavailable");
            return;
        }
        panic!("failed to start readelf: {error}");
    }
    let temp = Temp::new();
    let source = temp.0.join("vars.sg");
    fs::write(&source, VARS_SOURCE).unwrap();

    let release_bin = temp.0.join("vars_release");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build"])
            .arg(&source)
            .arg("-o")
            .arg(&release_bin),
    );
    assert_eq!(stdout(&mut Command::new(&release_bin)), "36\n");
    let release_info = stdout(
        Command::new("readelf")
            .env("LC_ALL", "C")
            .args(["--debug-dump=info"])
            .arg(&release_bin),
    );
    assert!(
        !release_info.contains("DW_TAG_formal_parameter")
            && !release_info.contains("DW_TAG_variable"),
        "non-debug build must not emit DWARF variable metadata: {release_info}"
    );

    let debug_bin = temp.0.join("vars_debug");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "--debug"])
            .arg(&source)
            .arg("-o")
            .arg(&debug_bin),
    );
    assert_eq!(stdout(&mut Command::new(&debug_bin)), "36\n");
    let info = stdout(
        Command::new("readelf")
            .env("LC_ALL", "C")
            .args(["--debug-dump=info"])
            .arg(&debug_bin),
    );
    for expected in [
        "DW_TAG_base_type",
        "DW_AT_name        : i64",
        "DW_AT_name        : f64",
        "DW_AT_name        : bool",
        "DW_TAG_subprogram",
        "DW_AT_frame_base",
        "DW_OP_reg6",
        "DW_TAG_formal_parameter",
        "DW_TAG_variable",
        "DW_AT_location",
        "DW_OP_fbreg:",
        "DW_AT_name        : a",
        "DW_AT_name        : scale",
        "DW_AT_name        : flag",
        "DW_AT_name        : doubled",
        "DW_AT_name        : acc",
        "DW_AT_name        : ratio",
        "DW_AT_name        : i",
        "DW_AT_name        : out",
    ] {
        assert!(info.contains(expected), "missing {expected:?} in:\n{info}");
    }
}

#[test]
fn gdb_inspects_args_and_locals() {
    if let Err(error) = Command::new("gdb").arg("--version").output() {
        if error.kind() == std::io::ErrorKind::NotFound {
            eprintln!("skipping GDB variable inspection because GDB is unavailable");
            return;
        }
        panic!("failed to start GDB: {error}");
    }
    let temp = Temp::new();
    let source = temp.0.join("vars.sg");
    fs::write(&source, VARS_SOURCE).unwrap();
    let binary = temp.0.join("vars");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "-g"])
            .arg(&source)
            .arg("-o")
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
                "break vars.sg:12",
                "-ex",
                "run",
                "-ex",
                "info args",
                "-ex",
                "info locals",
                "-ex",
                "print a",
                "-ex",
                "print scale",
                "-ex",
                "print flag",
                "-ex",
                "print doubled",
                "-ex",
                "print acc",
                "-ex",
                "print ratio",
                "-ex",
                "print i",
                "-ex",
                "continue",
                "-ex",
                "print acc",
                "-ex",
                "print i",
                "-ex",
                "delete 1",
                "-ex",
                "break vars.sg:15",
                "-ex",
                "continue",
                "-ex",
                "print acc",
                "-ex",
                "print out",
            ])
            .arg(&binary),
    );
    for expected in [
        "a = 10",
        "scale = 1.25",
        "flag = true",
        "doubled = 20",
        "acc = 20",
        "ratio = 1.75",
        "i = 1",
        "$1 = 10",
        "$2 = 1.25",
        "$3 = true",
        "$4 = 20",
        "$5 = 20",
        "$6 = 1.75",
        "$7 = 1",
        "$8 = 21",
        "$9 = 2",
        "$10 = 26",
        "$11 = 36",
    ] {
        assert!(
            output.lines().any(|line| line.trim() == expected),
            "expected {expected:?} in GDB output:\n{output}"
        );
    }

    let div_source = temp.0.join("div.sg");
    fs::write(&div_source, DIV_SOURCE).unwrap();
    let div_binary = temp.0.join("div");
    stdout(
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["v2", "build", "-g"])
            .arg(&div_source)
            .arg("-o")
            .arg(&div_binary),
    );
    let div_output = stdout(
        Command::new("gdb")
            .env("LC_ALL", "C")
            .args([
                "-nx",
                "-batch",
                "-iex",
                "set debuginfod enabled off",
                "-ex",
                "break div.sg:5",
                "-ex",
                "run",
                "-ex",
                "print d",
                "-ex",
                "print sum",
                "-ex",
                "print i",
                "-ex",
                "continue",
                "-ex",
                "print sum",
                "-ex",
                "print i",
            ])
            .arg(&div_binary),
    );
    for expected in ["$1 = 3", "$2 = 0", "$3 = 1", "$4 = 33", "$5 = 2"] {
        assert!(
            div_output.lines().any(|line| line.trim() == expected),
            "expected {expected:?} in div GDB output:\n{div_output}"
        );
    }
}
