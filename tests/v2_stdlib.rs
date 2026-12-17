use sangc::v2::cli::analyze;
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn both(source: &str, check: impl Fn(Output, &std::path::Path)) {
    both_args(source, &[], false, check);
}

fn both_args(
    source: &str,
    args: &[&str],
    limit_memory: bool,
    check: impl Fn(Output, &std::path::Path),
) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-stdlib-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir)
            .arg("v2")
            .args(args)
            .output()
            .unwrap()
    };
    fs::write(dir.join("binary"), b"a\0b").unwrap();
    let run = |executable: &std::path::Path, prefix: &[&str]| {
        let mut command = if limit_memory && cfg!(target_os = "linux") {
            let mut cmd = Command::new("sh");
            cmd.args(["-c", r#"ulimit -v 131072 && exec "$@""#, "test"])
                .arg(executable);
            cmd
        } else {
            Command::new(executable)
        };
        command
            .current_dir(&dir)
            .args(prefix)
            .args(args)
            .output()
            .unwrap()
    };
    check(
        run(
            std::path::Path::new(env!("CARGO_BIN_EXE_sangc")),
            &["v2", "run", "main.sg", "--"],
        ),
        &dir,
    );
    let build = cli(&["build", "main.sg", "-o", "program"]);
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    check(run(&dir.join("program"), &[]), &dir);
    fs::remove_dir_all(dir).unwrap();
}

fn success(out: Output, expected: &str) {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
}

#[test]
fn strings_are_immutable_byte_sequences() {
    both(
        r#"
fn join(a, b str) str { str_concat(a, b) }
fn score(b bool) i64 { if b { 1 } else { 0 } }
fn main() i64 {
    let s = join("a", "🍎")
    let part = str_slice(s, 1, 5)
    score(str_eq(part, "🍎")) + score(str_eq(str_slice(s, 5, 5), "")) +
    score(str_eq(s, "a🍎")) + 10 * str_len(part) + 100 * score(str_eq(part, s))
}"#,
        |out, _| success(out, "43\n"),
    );
}

#[test]
fn invalid_slices_trap_even_when_discarded() {
    for bounds in ["-1, 1", "2, 1", "0, 4"] {
        both(
            &format!(r#"fn main() i64 {{ str_slice("abc", {bounds}); 0 }}"#),
            |out, _| {
                assert_eq!(out.status.code(), Some(1));
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(stderr.contains("str_slice bounds out of range"), "{stderr}");
            },
        );
    }
}

#[test]
fn file_roundtrip_returns_byte_count_and_content() {
    let content = "🍎a".repeat(2000);
    let source = r#"
fn load(path str) Result<str, str> !io { read_file(path) }
fn main() i64 !io {
    let content = "CONTENT"
    match write_file("out", content) {
        Result::Ok(n) => match load("out") {
            Result::Ok(s) => if str_eq(s, content) { n } else { -1 },
            Result::Err(_) => -2,
        },
        Result::Err(_) => -3,
    }
}"#
    .replace("CONTENT", &content);
    both(&source, |out, dir| {
        success(out, "10000\n");
        assert_eq!(fs::read(dir.join("out")).unwrap(), content.as_bytes());
        fs::remove_file(dir.join("out")).unwrap();
    });
}

#[test]
fn discarded_write_truncates_an_existing_file() {
    both(
        r#"
fn main() i64 !io {
    write_file("out", "old")
    write_file("out", "")
    match read_file("out") { Result::Ok(s) => str_len(s), _ => -1 }
}"#,
        |out, dir| {
            success(out, "0\n");
            assert_eq!(fs::metadata(dir.join("out")).unwrap().len(), 0);
            fs::remove_file(dir.join("out")).unwrap();
        },
    );
}

#[test]
fn file_errors_are_matchable() {
    both(
        r#"
fn failed(r Result<str, str>) i64 {
    match r { Result::Err(e) => if str_len(e) > 0 { 1 } else { 0 }, _ => 0 }
}
fn main() i64 !io {
    let n = failed(read_file("missing")) + failed(read_file("binary"))
    match write_file(".", "") { Result::Err(_) => n, _ => 0 }
}"#,
        |out, _| success(out, "2\n"),
    );
}

#[test]
fn checks_types_and_propagates_io() {
    for (source, expected) in [
        (
            "fn main() i64 { str_len(1) }",
            "str_len argument 1 expects str",
        ),
        (r#"fn main() i64 { read_file("x"); 0 }"#, "!io"),
        (
            r#"fn put<T>(x T) i64 !io { write_file("x", ""); 0 }
            fn main() i64 { put(1) }"#,
            "!io",
        ),
        (
            r#"fn main() i64 !io { write_file("x", 1); 0 }"#,
            "write_file argument 2",
        ),
    ] {
        let error = analyze(source).err().expect("invalid call accepted");
        assert!(error.message.contains(expected), "{error}");
    }
}

#[test]
fn process_arguments_include_program_name_and_keep_integer_indexing() {
    both(
        r#"fn main() i64 !io { if str_len(arg_at(0)) > 0 { args_len() } else { 0 } }"#,
        |out, _| success(out, "1\n"),
    );
    both_args(
        r#"
fn main() i64 !io {
    if str_eq(arg_at(1), "42") {
        if str_eq(arg_at(2), "a b🍎") {
            if str_eq(arg_at(3), "--canonical") { arg(0) + args_len() } else { -3 }
        } else { -2 }
    } else { -1 }
}"#,
        &["42", "a b🍎", "--canonical"],
        false,
        |out, _| success(out, "46\n"),
    );
}

#[test]
fn argument_calls_require_io_and_checked_indices() {
    for body in ["args_len()", "str_len(arg_at(0))"] {
        let err = analyze(&format!("fn main() i64 {{ {body} }}"))
            .err()
            .unwrap();
        assert!(err.message.contains("!io"), "{err}");
    }
    for index in ["-1", "args_len()"] {
        both(
            &format!("fn main() i64 !io {{ arg_at({index}); 0 }}"),
            |out, _| {
                assert_eq!(out.status.code(), Some(1));
                assert!(String::from_utf8_lossy(&out.stderr).contains("arg_at index out of bounds"));
            },
        );
    }
}

#[test]
fn loop_regions_keep_live_strings_and_bound_temporary_memory() {
    // Each run creates over 256 MiB of temporary strings under a 128 MiB
    // address-space limit on Linux. The live data fits in a few KiB.
    let source = r#"
enum Item { Text(str), Empty, }
fn copy(x str) str { str_slice(str_concat(x, "!"), 0, str_len(x)) }
fn main() i64 {
    let original = str_concat("DATA", "z")
    mut text = original
    mut saved = Item::Empty
    mut i = 0
    while i < 2048 {
        for j in 0..16 {
            text = copy(text)
            if j == 0 { saved = Item::Text(text); 0 } else { 0 }
        }
        i = i + 1
    }
    match saved {
        Item::Text(s) => if str_eq(s, original) { str_len(text) } else { -1 },
        _ => -2,
    }
}"#
    .replace("DATA", &"x".repeat(4096));
    both_args(&source, &[], true, |out, _| success(out, "4097\n"));
}

#[test]
fn wc_counts_newlines_and_bytes_including_unterminated_text() {
    let wc = include_str!("../examples/v2/sg_wc.sg");
    both(wc, |out, _| success(out, "usage: sg_wc FILE\n"));
    both_args(wc, &["binary"], false, |out, _| {
        success(out, "file contains NUL\n")
    });
    let path = std::env::temp_dir().join(format!("sang wc {}.txt", std::process::id()));
    fs::write(&path, "abc\n🍎\nlast").unwrap();
    both_args(wc, &[path.to_str().unwrap()], false, |out, _| {
        success(out, "2 13\n")
    });
    fs::remove_file(path).unwrap();
}

#[test]
fn byte_at_returns_unsigned_utf8_bytes_and_checks_bounds() {
    both(
        r#"fn main() i64 { str_byte_at("a🍎", 1) * 1000 + str_byte_at("a🍎", 4) }"#,
        |out, _| success(out, "240142\n"),
    );
    for index in ["-1", "3"] {
        both(
            &format!(r#"fn main() i64 {{ str_byte_at("abc", {index}); 0 }}"#),
            |out, _| {
                assert_eq!(out.status.code(), Some(1));
                assert!(String::from_utf8_lossy(&out.stderr)
                    .contains("str_byte_at index out of bounds"));
            },
        );
    }
}

#[test]
fn decimal_conversions_cover_signed_limits_and_loop_lifetimes() {
    both(
        r#"
fn check(s str, n i64) i64 {
    match parse_int(s) {
        Result::Ok(value) => if value == n { 1 } else { 0 },
        _ => 0,
    }
}
fn same(s str, n i64) i64 {
    if str_eq(int_to_str(n), s) { check(s, n) } else { 0 }
}
fn main() i64 {
    let max = 9223372036854775807
    let min = 0 - max - 1
    mut saved = ""
    for i in 0..10 { saved = int_to_str(min + i) }
    same("0", 0) + same("-42", -42) + same("9223372036854775807", max) +
    same("-9223372036854775808", min) + check("+007", 7) + check(saved, min + 9)
}"#,
        |out, _| success(out, "6\n"),
    );
}

#[test]
fn formatting_alone_enables_loop_cleanup() {
    // With no other allocating calls, int_to_str must trigger loop regions.
    both_args(
        r#"
fn main() i64 {
    mut last = ""
    for i in 0..4000000 { last = int_to_str(i) }
    if str_eq(last, "3999999") { 1 } else { 0 }
}"#,
        &[],
        true,
        |out, _| success(out, "1\n"),
    );
}

#[test]
fn parse_int_rejects_malformed_and_out_of_range_inputs() {
    both(
        r#"
fn rejected(s str) i64 {
    match parse_int(s) {
        Result::Err(message) => if str_eq(message, "invalid integer") { 1 } else { 0 },
        _ => 0,
    }
}
fn main() i64 {
    rejected("") + rejected("+") + rejected("-") + rejected(" 1") + rejected("1 ") +
    rejected("12x") + rejected("1_0") + rejected("9223372036854775808") +
    rejected("-9223372036854775809") + rejected(str_slice("🍎", 0, 1))
}"#,
        |out, _| success(out, "10\n"),
    );
}

#[test]
fn sum_reads_signed_lines_and_reports_invalid_input() {
    let sum = include_str!("../examples/v2/sg_sum.sg");
    both(sum, |out, _| success(out, "usage: sg_sum FILE\n"));
    let path = std::env::temp_dir().join(format!("sang sum {}.txt", std::process::id()));
    for (data, expected) in [
        ("12\n-25\n+3", "-10\n"),
        ("40\n2\n", "42\n"),
        ("", "0\n"),
        ("1\n\n2", "invalid integer\n"),
    ] {
        fs::write(&path, data).unwrap();
        both_args(sum, &[path.to_str().unwrap()], false, |out, _| {
            success(out, expected)
        });
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn string_search_uses_byte_offsets_and_accepts_partial_utf8() {
    both(
        r#"
fn main() i64 {
    let s = "🍎ababa"
    if str_starts_with(s, "🍎a") && str_ends_with(s, "aba") &&
        str_find(s, "aba") == 4 && str_find(s, "b") == 5 &&
        str_find(s, str_slice(s, 1, 3)) == 1 &&
        str_find(s, "xyz") == -1 && str_find("", "longer") == -1 &&
        !str_starts_with("a", "ab") && !str_ends_with("a", "ba") &&
        str_starts_with("", "") && str_ends_with(s, "") && str_find("", "") == 0 {
        1
    } else { 0 }
}"#,
        |out, _| success(out, "1\n"),
    );
}
