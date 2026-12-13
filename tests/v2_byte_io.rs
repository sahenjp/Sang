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
