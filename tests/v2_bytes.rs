use sangc::v2::cli::analyze;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);

impl Source {
    fn new(text: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-bytes-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("main.sg"), text).unwrap();
        Self(dir)
    }

    fn cli(&self, action: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&self.0)
            .args(["v2", action, "main.sg"])
            .args(args)
            .output()
            .unwrap()
    }

    fn jit(&self) -> Output {
        self.cli("run", &[])
    }

    fn native(&self) -> Output {
        let build = self.cli("build", &["-o", "program"]);
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        Command::new(self.0.join("program")).output().unwrap()
    }
}

impl Drop for Source {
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

/// Runs the program under the JIT and as a native ELF and requires equal output.
fn both(text: &str, expected: &str) {
    let source = Source::new(text);
    assert_eq!(success(source.jit()), expected, "JIT: {text}");
    assert_eq!(success(source.native()), expected, "native: {text}");
}

fn both_value(text: &str, expected: i64) {
    both(text, &format!("{expected}\n"));
}

/// Both backends must stop with the same runtime diagnostic.
fn both_fail(text: &str, message: &str) {
    let source = Source::new(text);
    for (backend, out) in [("JIT", source.jit()), ("native", source.native())] {
        assert!(!out.status.success(), "{backend}: expected a runtime error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(message), "{backend}: {stderr}");
    }
}

fn rejects(text: &str, reason: &str) {
    let error = analyze(text).err().expect("expected rejection");
    assert!(error.message.contains(reason), "{text}: {}", error.message);
}

fn accepts(text: &str) {
    if let Err(error) = analyze(text) {
        panic!("{text}: {}", error.message);
    }
}

#[test]
fn bytes_allocates_filled_storage() {
    both_value(
        "fn main() i64 {
            let b = bytes(5, 3)
            len(b) * 100 + b[0] + b[4]
        }",
        506,
    );
    both_value("fn main() i64 { let b = bytes(0, 7); len(b) }", 0);
    both_value(
        "fn main() i64 { let n = 3; let b = bytes(n + 1, 0); len(b) }",
        4,
    );
}

#[test]
fn bytes_fill_is_truncated_to_eight_bits() {
    both_value("fn main() i64 { let b = bytes(1, 255); b[0] }", 255);
    both_value("fn main() i64 { let b = bytes(1, 256); b[0] }", 0);
    both_value("fn main() i64 { let b = bytes(1, 0 - 1); b[0] }", 255);
    both_value("fn main() i64 { let b = bytes(1, 300); b[0] }", 44);
}

#[test]
fn byte_reads_zero_extend_and_writes_wrap() {
    both_value(
        "fn main() i64 {
            mut b = bytes(4, 0)
            b[0] = 255
            b[1] = 256
            b[2] = 0 - 1
            b[3] = 511
            b[0] + 1000 * b[1] + 1000000 * b[2] + 1000000000 * b[3]
        }",
        255 + 255_000_000 + 255_000_000_000,
    );
    both_value(
        "fn main() i64 { mut b = bytes(1, 200); b[0] += 100; b[0] }",
        44,
    );
    both_value(
        "fn main() i64 { mut b = bytes(1, 7); b[0] = b[0] * 100; b[0] }",
        188,
    );
}

#[test]
fn byte_index_out_of_bounds_traps_like_buffers() {
    both_fail(
        "fn main() i64 { let b = bytes(3, 0); b[3] }",
        "index out of bounds",
    );
    both_fail(
        "fn main() i64 { let b = bytes(3, 0); b[0 - 1] }",
        "index out of bounds",
    );
    both_fail(
        "fn main() i64 { mut b = bytes(3, 0); b[5] = 1; 0 }",
        "index out of bounds",
    );
}

#[test]
fn push_pop_clear_track_length_and_wrap_values() {
    both_value(
        "fn main() i64 {
            mut b = bytes(0, 0)
            push(b, 1)
            push(b, 257)
            push(b, 0 - 1)
            let top = pop(b)
            len(b) * 1000 + top * 10 + b[1]
        }",
        2 * 1000 + 255 * 10 + 1,
    );
    both_value(
        "fn main() i64 {
            mut b = bytes(2, 9)
            clear(b)
            let after_clear = len(b)
            push(b, 5)
            after_clear * 100 + len(b) * 10 + b[0]
        }",
        15,
    );
    both_value(
        "fn main() i64 { mut b = bytes(0, 0); push(b, 4); push(b, 6) }",
        2,
    );
}

#[test]
fn pop_from_empty_bytes_traps() {
    both_fail(
        "fn main() i64 { mut b = bytes(0, 0); pop(b) }",
        "pop from empty buffer",
    );
    both_fail(
        "fn main() i64 { mut b = bytes(1, 0); clear(b); pop(b) }",
        "pop from empty buffer",
    );
}

#[test]
fn bytes_grow_across_allocator_size_classes() {
    both_value(
        "fn main() i64 {
            mut b = bytes(0, 0)
            for i in 0..6000 { push(b, i) }
            mut sum = 0
            for i in 0..len(b) { sum += b[i] }
            sum * 10000 + len(b)
        }",
        (0..6000i64).map(|i| i & 0xff).sum::<i64>() * 10000 + 6000,
    );
    both_value(
        "fn main() i64 {
            mut b = bytes(3000, 1)
            clear(b)
            for i in 0..5 { push(b, i + 250) }
            let last = pop(b)
            last * 10 + len(b)
        }",
        254 * 10 + 4,
    );
}

#[test]
fn bytes_of_views_ascii_without_copying() {
    both_value(
        "fn main() i64 {
            let s = bytes_of(\"AbZ\")
            len(s) * 1000000 + s[0] * 10000 + s[1] * 100 - s[2]
        }",
        3_000_000 + 65 * 10_000 + 98 * 100 - 90,
    );
    both_value("fn main() i64 { len(bytes_of(\"\")) }", 0);
}

#[test]
fn bytes_of_exposes_utf8_encoding() {
    // "é" is C3 A9, "あ" is E3 81 82 and "😀" is F0 9F 98 80.
    both_value(
        "fn main() i64 { let s = bytes_of(\"é\"); len(s) * 1000000 + s[0] * 1000 + s[1] }",
        2_000_000 + 195_000 + 169,
    );
    both_value(
        "fn main() i64 { let s = bytes_of(\"あ\"); s[0] + s[1] + s[2] + len(s) }",
        0xE3 + 0x81 + 0x82 + 3,
    );
    both_value(
        "fn main() i64 { let s = bytes_of(\"😀\"); s[0] + s[1] + s[2] + s[3] + len(s) }",
        0xF0 + 0x9F + 0x98 + 0x80 + 4,
    );
}

#[test]
fn bytes_of_runtime_strings_in_a_loop() {
    both_value(
        "fn main() i64 {
            mut total = 0
            for i in 0..5 {
                let digits = bytes_of(int_to_str(i * 111))
                total += len(digits) * 100 + digits[0]
            }
            total
        }",
        // 0 -> '0' (len 1), 111 -> '1' (len 3), 222 -> '2', 333 -> '3', 444 -> '4'.
        (100 + 48) + (300 + 49) + (300 + 50) + (300 + 51) + (300 + 52),
    );
}

#[test]
fn bytes_of_reads_are_bounds_checked() {
    both_fail(
        "fn main() i64 { let s = bytes_of(\"ab\"); s[2] }",
        "index out of bounds",
    );
}

#[test]
fn subslices_of_bytes_cover_empty_full_and_inner_ranges() {
    let prelude = "fn sum(xs [u8]) i64 {
        mut t = 0
        for i in 0..len(xs) { t += xs[i] }
        t
    }
    fn filled() i64 { 0 }";
    both_value(
        &format!(
            "{prelude}
            fn main() i64 {{
                mut b = bytes(6, 0)
                for i in 0..6 {{ b[i] = i + 1 }}
                let empty = b[3..3]
                let full = b[0..len(b)]
                let inner = b[1..4]
                len(empty) * 100000 + sum(empty) * 10000 + len(full) * 1000 + sum(full) * 10 + len(inner)
                    + inner[0] * 1000000
            }}"
        ),
        2_000_000 + 0 + 6_000 + 210 + 3,
    );
    both_value(
        "fn main() i64 {
            let b = bytes(4, 9)
            let tail = b[4..4]
            let head = b[0..0]
            len(tail) + len(head)
        }",
        0,
    );
}

#[test]
fn nested_subslices_compose_offsets() {
    both_value(
        "fn main() i64 {
            mut b = bytes(10, 0)
            for i in 0..10 { b[i] = i * 10 }
            let a = b[2..9]
            let c = a[1..5]
            let d = c[2..4]
            len(d) * 1000 + d[0] + d[1] * 0
        }",
        2_000 + 50,
    );
    both_value(
        "fn main() i64 {
            let s = bytes_of(\"hello world\")
            let w = s[6..11]
            let x = w[1..4]
            x[0] * 1000 + x[2] + len(x)
        }",
        111 * 1000 + 108 + 3,
    );
}

#[test]
fn subslices_work_for_i64_buffers_too() {
    both_value(
        "fn total(xs [i64]) i64 {
            mut t = 0
            for i in 0..len(xs) { t += xs[i] }
            t
        }
        fn main() i64 {
            mut b = buffer(6, 0)
            for i in 0..6 { b[i] = i * 100 }
            let mid = b[1..5]
            total(mid) * 10 + len(mid)
        }",
        (100 + 200 + 300 + 400) * 10 + 4,
    );
}

#[test]
fn views_pass_to_functions_and_split_recursively() {
    both_value(
        "fn fold(xs [u8]) i64 {
            if len(xs) == 0 { 0 }
            else if len(xs) == 1 { xs[0] }
            else {
                let mid = len(xs) / 2
                fold(xs[0..mid]) + fold(xs[mid..len(xs)])
            }
        }
        fn main() i64 {
            mut b = bytes(0, 0)
            for i in 0..100 { push(b, i) }
            fold(b)
        }",
        (0..100).sum(),
    );
}

#[test]
fn views_created_in_loops_reuse_one_frame() {
    both_value(
        "fn main() i64 {
            mut b = bytes(8, 0)
            for i in 0..8 { b[i] = i + 1 }
            mut t = 0
            for i in 0..7 {
                let w = b[i..i + 2]
                t += w[0] * w[1]
            }
            t
        }",
        (1..8).map(|i| i * (i + 1)).sum(),
    );
    both_value(
        "fn main() i64 {
            mut b = bytes(6, 1)
            mut t = 0
            for i in 0..6 {
                if i == 1 { continue }
                let w = b[i..6]
                if len(w) == 2 { break }
                t += len(w)
            }
            t
        }",
        6 + 4 + 3,
    );
}

#[test]
fn subslice_bounds_are_checked_at_runtime() {
    for bad in [
        "b[2..9]",
        "b[3..2]",
        "b[0 - 1..2]",
        "b[5..5]",
        "b[0..5]",
        "b[0..0 - 1]",
    ] {
        both_fail(
            &format!("fn main() i64 {{ let b = bytes(4, 1); let v = {bad}; len(v) }}"),
            "slice out of bounds",
        );
    }
    both_fail(
        "fn main() i64 { let s = bytes_of(\"abc\"); let v = s[1..4]; len(v) }",
        "slice out of bounds",
    );
    both_fail(
        "fn main() i64 {
            let b = bytes(8, 0)
            let a = b[2..6]
            let c = a[1..5]
            len(c)
        }",
        "slice out of bounds",
    );
    // A boundary-valued range stays valid.
    both_value(
        "fn main() i64 { let b = bytes(4, 1); let v = b[4..4]; len(v) }",
        0,
    );
}

#[test]
fn views_are_reborrowed_after_the_owner_resizes() {
    both_value(
        "fn main() i64 {
            mut b = bytes(4, 2)
            let before = b[0..4]
            let n = len(before)
            push(b, 7)
            let after = b[0..5]
            n * 100 + len(after) * 10 + after[4]
        }",
        400 + 50 + 7,
    );
}

#[test]
fn byte_stores_are_not_forwarded_past_their_truncation() {
    both_value(
        "fn main() i64 {
            let n = 4
            mut a = bytes(n, 0)
            for i in 0..n { a[i] = 300 + i }
            mut t = 0
            for i in 0..n { t = t + a[i] }
            t
        }",
        44 + 45 + 46 + 47,
    );
}

#[test]
fn compile_time_rejects_views_that_outlive_a_resize() {
    for resize in ["push(b, 1)", "pop(b)", "clear(b)"] {
        rejects(
            &format!(
                "fn main() i64 {{ mut b = bytes(4, 1); let v = b[0..2]; {resize}; len(v) }}"
            ),
            "borrowed view",
        );
        rejects(
            &format!(
                "fn main() i64 {{ mut b = bytes(4, 1); let v = b[0..2]; {resize}; v[0] }}"
            ),
            "borrowed view",
        );
    }
    rejects(
        "fn use_it(xs [u8]) i64 { len(xs) }
        fn main() i64 { mut b = bytes(4, 1); let v = b[1..3]; push(b, 1); use_it(v) }",
        "borrowed view",
    );
    rejects(
        "fn main() i64 { mut b = bytes(4, 1); let v = b[0..2]; let w = v[0..1]; clear(b); w[0] }",
        "borrowed view",
    );
    rejects(
        "fn main() i64 {
            mut b = bytes(4, 1)
            let v = b[0..2]
            mut t = 0
            for i in 0..3 { t += v[0]; push(b, i) }
            t
        }",
        "borrowed view",
    );
    rejects(
        "fn main() i64 {
            mut b = bytes(4, 1)
            let v = b[0..2]
            if len(v) == 2 { push(b, 1) } else { 0 }
            len(v)
        }",
        "borrowed view",
    );
}

#[test]
fn compile_time_accepts_views_dropped_before_the_resize() {
    accepts(
        "fn main() i64 {
            mut b = bytes(4, 1)
            let v = b[0..2]
            let n = len(v)
            push(b, 1)
            n
        }",
    );
    accepts(
        "fn main() i64 {
            mut b = bytes(4, 1)
            mut t = 0
            for i in 0..3 {
                let v = b[0..2]
                t += v[0]
                push(b, i)
            }
            t
        }",
    );
    accepts(
        "fn main() i64 { mut b = bytes(2, 1); let s = bytes_of(\"xy\"); push(b, 1); len(s) }",
    );
}

#[test]
fn compile_time_rejects_returning_views() {
    rejects(
        "fn id(xs [u8]) [u8] { xs } fn main() i64 { 0 }",
        "cannot return a borrowed slice",
    );
    rejects(
        "fn pick(xs [u8]) i64 { let v = xs[0..1]; v } fn main() i64 { 0 }",
        "returns i64, got [u8]",
    );
}

#[test]
fn compile_time_rejects_writing_through_slices() {
    rejects(
        "fn w(xs [u8]) i64 { xs[0] = 1; 0 } fn main() i64 { 0 }",
        "indexed assignment expects an owned",
    );
    rejects(
        "fn main() i64 { mut b = bytes(4, 0); let v = b[0..2]; v[0] = 1; 0 }",
        "indexed assignment expects an owned",
    );
    rejects(
        "fn main() i64 { let s = bytes_of(\"ab\"); s[0] = 1; 0 }",
        "indexed assignment expects an owned",
    );
    rejects(
        "fn main() i64 { let b = bytes(4, 0); b[0] = 1; 0 }",
        "cannot write through immutable buffer",
    );
}

#[test]
fn compile_time_rejects_copying_or_moving_the_owner() {
    rejects(
        "fn main() i64 { let b = bytes(4, 0); let c = b; 0 }",
        "cannot copy or move buffer binding",
    );
    rejects(
        "fn main() i64 { mut b = bytes(4, 0); b = bytes(2, 0); 0 }",
        "cannot replace buffer binding",
    );
    rejects(
        "fn take(b bytes) i64 { 0 } fn main() i64 { 0 }",
        "unknown type",
    );
}

#[test]
fn compile_time_rejects_element_and_argument_mismatches() {
    rejects(
        "fn f(xs [u8]) i64 { 0 } fn main() i64 { let b = buffer(2, 0); f(b) }",
        "expects",
    );
    rejects(
        "fn f(xs [i64]) i64 { 0 } fn main() i64 { let b = bytes(2, 0); f(b) }",
        "expects",
    );
    rejects("fn main() i64 { len(bytes_of(5)) }", "bytes_of");
    rejects("fn main() i64 { let b = bytes(2); 0 }", "expects 2 arguments");
    rejects(
        "fn main() i64 { let b = bytes(2, 0); let v = b[0..true]; 0 }",
        "slice bound expects i64",
    );
    rejects(
        "fn main() i64 { let x = 5; let v = x[0..1]; 0 }",
        "slicing expects a buffer or slice",
    );
}

#[test]
fn jit_and_native_agree_on_a_mixed_program() {
    let text = "fn checksum(xs [u8]) i64 {
            mut h = 17
            for i in 0..len(xs) { h = (h * 31 + xs[i]) % 1000003 }
            h
        }
        fn main() i64 {
            mut b = bytes(0, 0)
            let text = bytes_of(\"héllo, wörld\")
            for i in 0..len(text) { push(b, text[i] + i) }
            let head = b[0..5]
            let tail = b[5..len(b)]
            checksum(head) * 7 + checksum(tail) + checksum(text[2..9]) + pop(b)
        }";
    let source = Source::new(text);
    let jit = success(source.jit());
    let native = success(source.native());
    assert_eq!(jit, native);
    assert!(jit.trim().parse::<i64>().is_ok(), "{jit}");
}

#[test]
fn verify_fails_closed_on_byte_operations() {
    let source = Source::new("fn main() i64 { let b = bytes(2, 1); let v = b[0..1]; v[0] }");
    let out = source.cli("verify", &["--json"]);
    let json = String::from_utf8_lossy(&out.stdout);
    assert!(json.contains("\"verdict\":\"unknown\""), "{json}");
    assert!(!json.contains("\"verdict\":\"proved\""), "{json}");
}

#[test]
fn formatter_keeps_index_and_slice_syntax_tight() {
    let source = Source::new(
        "fn f(x [u8]) i64 { let t = x[ 1 .. len(x) ]; t[0] }\nfn main() i64 { mut b = bytes(3, 1); b[0] += 1; f(b) }\n",
    );
    let out = success(source.cli("fmt", &[]));
    assert!(out.contains("x[1..len(x)]"), "{out}");
    assert!(out.contains("b[0] += 1;"), "{out}");
    assert!(out.contains("fn f(x [u8])"), "{out}");
}
