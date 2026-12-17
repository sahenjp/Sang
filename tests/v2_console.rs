use sangc::v2::cli::analyze;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-console-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn both(source: &str, check: impl Fn(&str, Output)) {
    let dir = TempDir::new();
    let file = dir.path().join("main.sg");
    fs::write(&file, source).unwrap();
    let compiler = env!("CARGO_BIN_EXE_sangc");

    let check_out = Command::new(compiler)
        .current_dir(dir.path())
        .args(["v2", "check", "main.sg"])
        .output()
        .unwrap();
    assert!(
        check_out.status.success(),
        "check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    let jit_out = Command::new(compiler)
        .current_dir(dir.path())
        .args(["v2", "run", "main.sg"])
        .output()
        .unwrap();
    check("JIT", jit_out);

    let build_out = Command::new(compiler)
        .current_dir(dir.path())
        .args(["v2", "build", "main.sg", "-o", "program"])
        .output()
        .unwrap();
    assert!(
        build_out.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );

    let aot_out = Command::new(dir.path().join("program"))
        .current_dir(dir.path())
        .output()
        .unwrap();
    check("AOT", aot_out);
}

#[test]
fn print_println_and_eprintln_route_streams_and_return_zero() {
    let source = r#"
fn main() i64 !io {
    let a = print("hello ")
    let b = println("world🍎")
    let c = print("")
    let d = println("")
    let e = eprintln("warn line")
    let f = eprintln("")
    let sum = a + b + c + d + e + f
    if sum == 0 {
        println(str_concat("sum=", int_to_str(sum)))
    } else {
        exit(9)
    }
}
"#;
    both(source, |backend, out| {
        assert_eq!(out.status.code(), Some(0), "{backend}");
        assert_eq!(
            out.stdout, b"hello world\xf0\x9f\x8d\x8e\n\nsum=0\n",
            "{backend}"
        );
        assert_eq!(out.stderr, b"warn line\n\n", "{backend}");
    });
}

#[test]
fn print_and_eprintln_handle_non_utf8_bytes() {
    let source = r#"
fn main() i64 !io {
    let b = str_slice("🍎", 0, 1)
    print(b)
    println(b)
    eprintln(b)
}
"#;
    both(source, |backend, out| {
        assert_eq!(out.status.code(), Some(0), "{backend}");
        assert_eq!(out.stdout, b"\xf0\xf0\n", "{backend}");
        assert_eq!(out.stderr, b"\xf0\n", "{backend}");
    });
}

#[test]
fn exit_terminates_immediately_with_valid_codes() {
    for code in [0, 1, 42, 255] {
        let source = format!(
            r#"
fn main() i64 !io {{
    println("before")
    eprintln("err-before")
    let _never = exit({code})
    println("after")
    eprintln("err-after")
    99
}}
"#
        );
        both(&source, |backend, out| {
            assert_eq!(out.status.code(), Some(code), "{backend} code={code}");
            assert_eq!(out.stdout, b"before\n", "{backend} code={code}");
            assert_eq!(out.stderr, b"err-before\n", "{backend} code={code}");
        });
    }
}

#[test]
fn exit_flushes_buffered_output_before_terminating() {
    both(
        r#"
fn main() i64 !io {
    write_byte(65)
    print("bc")
    eprintln("diag")
    exit(7)
}
"#,
        |backend, out| {
            assert_eq!(out.status.code(), Some(7), "{backend}");
            assert_eq!(out.stdout, b"Abc", "{backend}");
            assert_eq!(out.stderr, b"diag\n", "{backend}");
        },
    );

    both(
        r#"
fn main() i64 !io {
    write_byte(88)
    exit(0)
}
"#,
        |backend, out| {
            assert_eq!(out.status.code(), Some(0), "{backend}");
            assert_eq!(out.stdout, b"X", "{backend}");
            assert!(out.stderr.is_empty(), "{backend}");
        },
    );

    both(
        r#"
fn main() i64 !io {
    write_byte(90)
    exit(-1)
}
"#,
        |backend, out| {
            assert_eq!(out.status.code(), Some(1), "{backend}");
            assert_eq!(out.stdout, b"Z", "{backend}");
            assert_eq!(
                String::from_utf8_lossy(&out.stderr),
                "sang runtime error: exit code out of range\n",
                "{backend}"
            );
        },
    );
}

#[test]
fn exit_rejects_out_of_range_codes_with_checked_diagnostic() {
    for expr in [
        "-1",
        "-100",
        "256",
        "1000",
        "9223372036854775807",
        "0 - 9223372036854775807 - 1",
    ] {
        let source = format!("fn main() i64 !io {{ exit({expr}) }}\n");
        both(&source, |backend, out| {
            assert_eq!(out.status.code(), Some(1), "{backend} expr={expr}");
            assert!(out.stdout.is_empty(), "{backend} expr={expr}");
            assert_eq!(
                String::from_utf8_lossy(&out.stderr),
                "sang runtime error: exit code out of range\n",
                "{backend} expr={expr}"
            );
        });
    }
}

#[test]
fn reachable_console_builtins_suppress_implicit_main_integer() {
    for call in [
        r#"print("x")"#,
        r#"println("x")"#,
        r#"eprintln("x")"#,
        "exit(2)",
    ] {
        let untaken = format!(
            "fn maybe(flag bool) i64 !io {{ if flag {{ {call} }} else {{ 42 }} }}\n\
             fn main() i64 !io {{ maybe(false) }}\n"
        );
        both(&untaken, |backend, out| {
            assert_eq!(out.status.code(), Some(0), "{backend} call={call}");
            assert!(out.stdout.is_empty(), "{backend} call={call}");
            assert!(out.stderr.is_empty(), "{backend} call={call}");
        });
    }

    // Reachable through an effect handler arm.
    let via_handler = r#"
effect Ping {
    op ping(x i64) i64
}
fn trigger() i64 !Ping {
    perform Ping::ping(1)
}
fn main() i64 !io {
    handle {
        trigger()
    } with {
        Ping::ping(x) => {
            println(int_to_str(x))
            resume(99)
        }
    }
}
"#;
    both(via_handler, |backend, out| {
        assert_eq!(out.status.code(), Some(0), "{backend}");
        assert_eq!(out.stdout, b"1\n", "{backend}");
        assert!(out.stderr.is_empty(), "{backend}");
    });
}

#[test]
fn unreachable_console_helpers_preserve_implicit_main_integer() {
    for helper in [
        r#"fn unused() i64 !io { print("no") }"#,
        r#"fn unused() i64 !io { println("no") }"#,
        r#"fn unused() i64 !io { eprintln("no") }"#,
        "fn unused() i64 !io { exit(5) }",
        r#"fn leaf() i64 !io { println("no") }
fn unused(x i64) i64 !io { leaf() + x }"#,
    ] {
        let source = format!("{helper}\nfn main() i64 {{ 42 }}\n");
        both(&source, |backend, out| {
            assert_eq!(out.status.code(), Some(0), "{backend} helper={helper}");
            assert_eq!(out.stdout, b"42\n", "{backend} helper={helper}");
            assert!(out.stderr.is_empty(), "{backend} helper={helper}");
        });
    }
}

#[test]
fn checks_io_effect_types_arity_and_builtin_collisions() {
    for (source, expected) in [
        (r#"fn main() i64 { print("x") }"#, "!io"),
        (r#"fn main() i64 { println("x") }"#, "!io"),
        (r#"fn main() i64 { eprintln("x") }"#, "!io"),
        ("fn main() i64 { exit(0) }", "!io"),
        (
            r#"fn helper<T>(x T) i64 !io { println("hi"); 0 }
fn main() i64 { helper(1) }"#,
            "!io",
        ),
        (
            r#"fn main() i64 !io { print(1) }"#,
            "print argument 1 expects str, got i64",
        ),
        (
            r#"fn main() i64 !io { println(true) }"#,
            "println argument 1 expects str, got bool",
        ),
        (
            r#"fn main() i64 !io { eprintln(1) }"#,
            "eprintln argument 1 expects str, got i64",
        ),
        (
            r#"fn main() i64 !io { exit("0") }"#,
            "exit argument 1 expects i64, got str",
        ),
        (
            r#"fn main() i64 !io { print() }"#,
            "print expects 1 arguments, got 0",
        ),
        (
            r#"fn main() i64 !io { println("a", "b") }"#,
            "println expects 1 arguments, got 2",
        ),
        (
            r#"fn main() i64 !io { eprintln() }"#,
            "eprintln expects 1 arguments, got 0",
        ),
        (
            r#"fn main() i64 !io { exit() }"#,
            "exit expects 1 arguments, got 0",
        ),
        (
            r#"fn print(s str) i64 { 0 }
fn main() i64 { 0 }"#,
            "collides with a builtin",
        ),
        (
            r#"extern "C" fn exit(code i64) i64
fn main() i64 { 0 }"#,
            "collides with a builtin",
        ),
        (
            r#"fn main() i64 { let println = 1; println }"#,
            "collides with a builtin",
        ),
        (
            r#"fn main() i64 { let eprintln = 1; eprintln }"#,
            "collides with a builtin",
        ),
    ] {
        let error = analyze(source).err().expect("invalid program accepted");
        assert!(
            error.message.contains(expected),
            "source:\n{source}\nexpected: {expected}\ngot: {error}"
        );
    }
}

#[test]
fn windows_x86_64_cross_build_links_console_builtins() {
    let dir = TempDir::new();
    let compiler = env!("CARGO_BIN_EXE_sangc");

    // Exercise both runtime variants: bytes (reachable console I/O) and print (unused helper).
    let cases = [
        (
            "active.sg",
            "active.exe",
            r#"
fn main() i64 !io {
    print("a")
    println("b")
    eprintln("c")
    exit(0)
}
"#,
        ),
        (
            "unused.sg",
            "unused.exe",
            r#"
fn unused() i64 !io {
    print("a")
    println("b")
    eprintln("c")
    exit(1)
}
fn main() i64 { 42 }
"#,
        ),
    ];

    for (src, exe, content) in cases {
        fs::write(dir.path().join(src), content).unwrap();
        let build = Command::new(compiler)
            .current_dir(dir.path())
            .args(["v2", "build", "--target", "windows-x86_64", src, "-o", exe])
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "windows build failed for {src}: {}",
            String::from_utf8_lossy(&build.stderr)
        );
        let bytes = fs::read(dir.path().join(exe)).unwrap();
        assert_eq!(&bytes[..2], b"MZ");
        let pe = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
        assert_eq!(&bytes[pe..pe + 4], b"PE\0\0");
        assert_eq!(
            u16::from_le_bytes(bytes[pe + 4..pe + 6].try_into().unwrap()),
            0x8664
        );
        assert!(bytes
            .windows(b"kernel32.dll".len())
            .any(|window| window == b"kernel32.dll"));
    }
}
