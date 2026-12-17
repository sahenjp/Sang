use sangc::v2::cli::analyze;
use std::{
    fs::{self, File},
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const CAT: &str = include_str!("../examples/v2/cat_bytes.sg");

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn check_both(source: &str, cases: &[(&[u8], &[u8])]) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = Scratch(std::env::temp_dir().join(format!(
        "sang-byte-io-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir(&dir.0).unwrap();
    let file = dir.0.join("main.sg");
    let binary = dir.0.join("main");
    let input = dir.0.join("stdin");
    fs::write(&file, source).unwrap();
    let compiler = env!("CARGO_BIN_EXE_sangc");
    let build = Command::new(compiler)
        .args(["v2", "build"])
        .arg(&file)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let mut jit = Command::new(compiler);
    jit.args(["v2", "run"]).arg(&file);
    for &(bytes, expected) in cases {
        // File-backed stdin avoids blocking on a full stdout pipe during large copies.
        fs::write(&input, bytes).unwrap();
        for (backend, cmd) in [("JIT", &mut jit), ("AOT", &mut Command::new(&binary))] {
            let out = cmd.stdin(File::open(&input).unwrap()).output().unwrap();
            assert!(
                out.status.success(),
                "{backend}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(out.stdout.len(), expected.len(), "{backend}");
            if let Some(offset) = out.stdout.iter().zip(expected).position(|(a, b)| a != b) {
                panic!(
                    "{backend} byte {offset}: got {}, expected {}",
                    out.stdout[offset], expected[offset]
                );
            }
            eprintln!("{backend}: {} bytes matched", expected.len());
        }
    }
}

#[test]
fn cat_copies_empty_and_8_mib_binary_streams() {
    let payload: Vec<u8> = (0..=255).cycle().take(8 * 1024 * 1024).collect();
    check_both(CAT, &[(&[], &[]), (&payload, &payload)]);
}

#[test]
fn byte_io_passes_mir_ownership_with_live_buffers() {
    let source = "fn emit(a [i64]) i64 { write_byte(a[0]) }
        fn main() i64 {
            mut a = buffer(1, 0);
            a[0] = read_byte();
            let b = emit(a);
            write_byte(b + 1)
        }";
    // analyze builds MIR and runs ownership::verify_program.
    analyze(source).unwrap();
    check_both(
        source,
        &[(&[255], &[255, 0]), (&[], &[255, 0]), (&[0], &[0, 1])],
    );
}

#[test]
fn read_byte_distinguishes_eof_from_ff() {
    check_both(
        "fn main() i64 { read_byte() }",
        &[(&[], b"-1\n"), (&[255], b"255\n"), (&[0], b"0\n")],
    );
}

#[test]
fn byte_io_rejects_invalid_calls_and_conditions() {
    for (body, message) in [
        ("read_byte(1)", "read_byte expects 0 arguments"),
        ("write_byte()", "write_byte expects 1 argument"),
        ("write_byte(1 == 2)", "write_byte expects i64"),
        ("while 1 {} 0", "while condition expects bool"),
    ] {
        let error = analyze(&format!("fn main() i64 {{ {body} }}"))
            .err()
            .expect("invalid program");
        assert!(error.message.contains(message), "{error}");
    }
}

#[test]
fn unreachable_write_byte_keeps_the_printed_main_result() {
    // A library helper nobody calls must not silence the implicit `main`
    // result, whichever backend runs the program.
    for source in [
        "fn unused_helper(x i64) i64 { write_byte(1) }\nfn main() i64 { 42 }\n",
        "fn writer() i64 { write_byte(66) }\nfn unused(x i64) i64 { writer() + x }\nfn main() i64 { 42 }\n",
    ] {
        check_both(source, &[(&[], b"42\n")]);
    }
}

#[test]
fn reachable_write_byte_still_replaces_the_printed_main_result() {
    check_both(
        "fn writer(value i64) i64 { write_byte(value) }\nfn relay() i64 { writer(66) }\nfn main() i64 { relay() }\n",
        &[(&[], b"B")],
    );
    // Reachability is static: a write that a reachable function cannot execute
    // in this run still selects byte output, as it did before reachability.
    check_both(
        "fn maybe(flag bool) i64 { if flag { write_byte(65) } else { 0 } }\nfn main() i64 { maybe(false) }\n",
        &[(&[], b"")],
    );
}

#[test]
fn byte_io_preserves_partial_blocks_and_repeated_eof() {
    let data = vec![b'x'; 8192 * 2 + 17];
    let mut expected = data.clone();
    expected.extend_from_slice(b"done\n");
    check_both(
        r#"fn main() i64 !io {
            mut byte = read_byte()
            while byte >= 0 {
                write_byte(byte)
                byte = read_byte()
            }
            if read_byte() == -1 && read_byte() == -1 { println("done") } else { exit(3) }
        }"#,
        &[(&data, &expected)],
    );
}

#[test]
fn lines_keep_delimiters_and_recover_after_nul_across_refills() {
    let mut payload = Vec::new();
    for len in [4078, 4079, 4080, 8191, 8192, 8193, 70000] {
        payload.extend(vec![b'x'; len]);
        payload.push(b'\n');
    }
    let mut expected = payload.clone();
    payload.extend(vec![b'b'; 12000]);
    payload.push(0);
    payload.extend(vec![b'c'; 17000]);
    payload.extend_from_slice(b"\nvalid\n\0tail");
    expected.extend_from_slice(b"line contains NUL\nvalid\nline contains NUL\n");
    check_both(
        r#"fn main() i64 !io {
            mut more = true
            while more {
                match read_line() {
                    Result::Ok(line) => {
                        more = str_len(line) != 0
                        print(line)
                    },
                    Result::Err(reason) => println(reason),
                }
            }
            match read_line() {
                Result::Ok(end) => if str_len(end) == 0 { 0 } else { exit(2) },
                Result::Err(_) => exit(3),
            }
        }"#,
        &[
            (&[], &[]),
            (b"\n\r\n\xff\n", b"\n\r\n\xff\n"),
            ("東京\r\n大阪".as_bytes(), "東京\r\n大阪".as_bytes()),
            (&payload, &expected),
        ],
    );
}

#[test]
fn lines_and_bytes_share_one_cursor_and_preserve_saved_strings() {
    let mut payload = b"!first line\n".to_vec();
    let mut expected = b"!first line\n".to_vec();
    for value in (0..2500).rev() {
        payload.extend_from_slice(b">more text\n");
        expected.extend_from_slice(format!(">{value}\n").as_bytes());
    }
    expected.extend_from_slice(b"first line\n");
    check_both(
        r#"fn main() i64 !io {
            mut saved = ""
            for i in 0..2501 {
                write_byte(read_byte())
                match read_line() {
                    Result::Ok(line) => {
                        if i == 0 {
                            saved = line
                            print(saved)
                        } else {
                            println(int_to_str(2500 - i))
                        }
                    },
                    Result::Err(_) => exit(2),
                }
            }
            if read_byte() == -1 { print(saved) } else { exit(3) }
        }"#,
        &[(&payload, &expected)],
    );
}

#[test]
fn read_line_has_a_result_type_and_requires_io() {
    analyze("fn get() Result<str, str> !io { read_line() } fn main() i64 !io { get(); 0 }")
        .unwrap();
    for (source, message) in [
        ("fn main() i64 { read_line(); 0 }", "io"),
        (
            "fn main() i64 !io { read_line(1); 0 }",
            "read_line expects 0 arguments",
        ),
        ("fn main() i64 !io { str_len(read_line()) }", "expects str"),
    ] {
        let err = analyze(source).err().expect("invalid read_line call");
        assert!(err.message.contains(message), "{err}");
    }
}

#[test]
fn escaped_literals_roundtrip_without_reinterpreting_plain_paths() {
    let source = r#"fn main() i64 !io {
        print("C:\new\test\")
        print(e"\r\n\t\"東京\"\\\u{1F34E}\n")
    }"#;
    let analysis = analyze(source).unwrap();
    let formatted = sangc::v2::format::format(&analysis.parsed);
    assert_eq!(
        sangc::v2::format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
    check_both(
        &formatted,
        &[(&[], "C:\\new\\test\\\r\n\t\"東京\"\\🍎\n".as_bytes())],
    );
    for invalid in [
        r"\q",
        r"\u{}",
        r"\u{0}",
        r"\u{D800}",
        r"\u{110000}",
        r"\u{1",
        r"\果",
    ] {
        let source = format!(r#"fn main() i64 {{ str_len(e"前{invalid}") }}"#);
        let error = analyze(&source).err().expect("invalid escape");
        let span = error.span.unwrap();
        assert_eq!(Some(span.start), source.find('\\'));
        assert!(source.get(span).is_some());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn long_lines_grow_without_a_second_mapping_and_invalid_tails_are_drained() {
    let dir = Scratch(std::env::temp_dir().join(format!("sang-long-line-{}", std::process::id())));
    fs::create_dir(&dir.0).unwrap();
    let source = dir.0.join("main.sg");
    let input = dir.0.join("input");
    let binary = dir.0.join("main");
    fs::write(
        &source,
        r#"fn main() i64 !io {
        match read_line() {
            Result::Ok(s) => str_find(s, "aaaaaaaaab"),
            Result::Err(msg) => if str_eq(msg, "line contains NUL") { read_byte() } else { -2 },
        }
    }"#,
    )
    .unwrap();
    let compiler = env!("CARGO_BIN_EXE_sangc");
    assert!(Command::new(compiler)
        .args(["v2", "build"])
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .status()
        .unwrap()
        .success());
    let mut data = vec![b'a'; 17 * 1024 * 1024];
    data.extend_from_slice(b"b\n");
    fs::write(&input, &data).unwrap();
    let run = |limit: &str, cmd: &[&str]| {
        let output = Command::new("sh")
            .args([
                "-c",
                r#"ulimit -v "$1" && shift && exec "$@""#,
                "test",
                limit,
            ])
            .args(cmd)
            .current_dir(&dir.0)
            .stdin(File::open(&input).unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    assert_eq!(run("40960", &["./main"]), format!("{}\n", data.len() - 11));

    // A sparse file supplies a NUL followed by a long invalid tail.
    use std::io::Write;
    let mut file = File::create(&input).unwrap();
    file.set_len(128 * 1024 * 1024).unwrap();
    std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0)).unwrap();
    file.write_all(b"\nZ").unwrap();
    assert_eq!(run("131072", &[compiler, "v2", "run", "main.sg"]), "90\n");
}
