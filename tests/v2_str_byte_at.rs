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
            "sang-v2-str-byte-at-{}-{unique}-{}",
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

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("v2")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn run_binary(path: &Path, args: &[&str]) -> Output {
    Command::new(path).args(args).output().unwrap()
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "expected success, got {:?}: {}",
        out.status.code(),
        stderr_str(out)
    );
}

fn assert_backends_ok(dir: &TempDir, source: &str, args: &[&str], expected_stdout: &str) {
    dir.write("main.sg", source);
    let mut jit_args = vec!["run", "main.sg"];
    if !args.is_empty() {
        jit_args.push("--");
        jit_args.extend_from_slice(args);
    }
    let jit = cli(&dir.0, &jit_args);
    assert_success(&jit);
    assert_eq!(stdout_str(&jit), expected_stdout, "JIT stdout mismatch");

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"), args);
    assert_success(&aot);
    assert_eq!(stdout_str(&aot), expected_stdout, "AOT stdout mismatch");
}

fn assert_backends_trap(dir: &TempDir, source: &str, args: &[&str], expected_diagnostic: &str) {
    dir.write("main.sg", source);
    let mut jit_args = vec!["run", "main.sg"];
    if !args.is_empty() {
        jit_args.push("--");
        jit_args.extend_from_slice(args);
    }
    let jit = cli(&dir.0, &jit_args);
    assert_eq!(jit.status.code(), Some(1), "JIT should trap");
    assert!(
        stderr_str(&jit).contains(expected_diagnostic),
        "JIT stderr missing {expected_diagnostic:?}: {}",
        stderr_str(&jit)
    );

    let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
    assert_success(&build);
    let aot = run_binary(&dir.join("program"), args);
    assert_eq!(aot.status.code(), Some(1), "AOT should trap");
    assert!(
        stderr_str(&aot).contains(expected_diagnostic),
        "AOT stderr missing {expected_diagnostic:?}: {}",
        stderr_str(&aot)
    );
}

#[test]
fn dominating_str_len_preserves_values_utf8_and_bounds_traps_in_jit_and_aot() {
    let dir = TempDir::new();
    let source = r#"
fn probe(s str, idx i64) i64 {
    let n = str_len(s)
    if n < 0 { 0 } else { str_byte_at(s, idx) }
}

fn main() i64 !io {
    let s = arg_at(1)
    let idx = arg(1)
    probe(s, idx)
}
"#;

    // Boundary and interior ASCII bytes.
    assert_backends_ok(&dir, source, &["abc", "0"], "97\n");
    assert_backends_ok(&dir, source, &["abc", "2"], "99\n");

    // Non-ASCII UTF-8 bytes must zero-extend to 0..=255, never sign-extend.
    assert_backends_ok(&dir, source, &["あ", "0"], "227\n");
    assert_backends_ok(&dir, source, &["あ", "1"], "129\n");
    assert_backends_ok(&dir, source, &["あ", "2"], "130\n");

    // Negative and end/past-end indices must trap with exact diagnostic.
    let oob = "str_byte_at index out of bounds";
    assert_backends_trap(&dir, source, &["abc", "-1"], oob);
    assert_backends_trap(&dir, source, &["abc", "-9223372036854775808"], oob);
    assert_backends_trap(&dir, source, &["abc", "3"], oob);
    assert_backends_trap(&dir, source, &["abc", "4"], oob);
    assert_backends_trap(&dir, source, &["abc", "9223372036854775807"], oob);

    // Empty string must trap at 0 and -1.
    assert_backends_trap(&dir, source, &["", "0"], oob);
    assert_backends_trap(&dir, source, &["", "-1"], oob);
}

#[test]
fn different_strings_do_not_share_dominating_length() {
    let dir = TempDir::new();
    let source = r#"
fn read_second(long_s str, short_s str, idx i64) i64 {
    let n = str_len(long_s)
    let _first = str_byte_at(long_s, 0)
    if n > 0 {
        str_byte_at(short_s, idx)
    } else {
        0
    }
}

fn main() i64 !io {
    read_second(arg_at(1), arg_at(2), arg(2))
}
"#;

    assert_backends_ok(&dir, source, &["abcdefgh", "xy", "1"], "121\n");
    assert_backends_trap(
        &dir,
        source,
        &["abcdefgh", "xy", "2"],
        "str_byte_at index out of bounds",
    );
    assert_backends_trap(
        &dir,
        source,
        &["abcdefgh", "xy", "5"],
        "str_byte_at index out of bounds",
    );
    assert_backends_trap(
        &dir,
        source,
        &["abcdefgh", "xy", "-1"],
        "str_byte_at index out of bounds",
    );
}

#[test]
fn reassignment_invalidates_prior_length_across_straight_branch_and_loop() {
    let dir = TempDir::new();
    let oob = "str_byte_at index out of bounds";

    // Straight-line reassignment from long to short string.
    let straight = r#"
fn main() i64 {
    mut s = "hello"
    let n = str_len(s)
    s = "hi"
    if n > 0 { str_byte_at(s, arg(0)) } else { 0 }
}
"#;
    assert_backends_ok(&dir, straight, &["1"], "105\n");
    assert_backends_trap(&dir, straight, &["2"], oob);
    assert_backends_trap(&dir, straight, &["4"], oob);

    // Conditional reassignment in a branch.
    let conditional = r#"
fn main() i64 {
    mut s = "hello"
    let n = str_len(s)
    if arg(0) == 1 {
        s = "hi"
        0
    } else {
        0
    }
    if n > 0 { str_byte_at(s, arg(1)) } else { 0 }
}
"#;
    assert_backends_ok(&dir, conditional, &["0", "4"], "111\n");
    assert_backends_ok(&dir, conditional, &["1", "1"], "105\n");
    assert_backends_trap(&dir, conditional, &["1", "2"], oob);
    assert_backends_trap(&dir, conditional, &["1", "4"], oob);

    // Reassignment inside a loop after the first `str_byte_at` use.
    let in_loop = r#"
fn main() i64 {
    mut s = "hello"
    let n = str_len(s)
    mut i = 0
    mut sum = 0
    while i < 2 {
        sum = sum + str_byte_at(s, arg(0))
        s = "hi"
        i = i + 1
    }
    if n > 0 { sum } else { 0 }
}
"#;
    // Index 1 is valid in both "hello" ('e'=101) and "hi" ('i'=105).
    assert_backends_ok(&dir, in_loop, &["1"], "206\n");
    // Index 3 is valid in "hello" on iter 0, but must trap on "hi" on iter 1.
    assert_backends_trap(&dir, in_loop, &["3"], oob);

    // Reassignment followed by a fresh `str_len` uses the new length.
    let refreshed = r#"
fn main() i64 {
    mut s = "hello"
    let old = str_len(s)
    s = "hi"
    let fresh = str_len(s)
    if old > fresh {
        str_byte_at(s, arg(0))
    } else {
        0
    }
}
"#;
    assert_backends_ok(&dir, refreshed, &["1"], "105\n");
    assert_backends_trap(&dir, refreshed, &["2"], oob);
    assert_backends_trap(&dir, refreshed, &["-1"], oob);

    // Immutable snapshot before reassignment preserves its own length, while `s` traps.
    let snapshot = r#"
fn main() i64 {
    mut s = "hello"
    if arg(0) == 1 {
        s = "world"
        0
    } else {
        0
    }
    let n = str_len(s)
    let snap = s
    s = "hi"
    if arg(1) == 0 {
        if n > 0 { str_byte_at(snap, 4) } else { 0 }
    } else {
        str_byte_at(s, 4)
    }
}
"#;
    assert_backends_ok(&dir, snapshot, &["0", "0"], "111\n");
    assert_backends_ok(&dir, snapshot, &["1", "0"], "100\n");
    assert_backends_trap(&dir, snapshot, &["0", "1"], oob);
}

#[test]
fn nested_loops_and_shifted_bindings_invalidate_lengths() {
    let dir = TempDir::new();
    let oob = "str_byte_at index out of bounds";
    let nested = r#"
fn main() i64 {
    mut s = "hello"
    let short = "hi"
    mut total = str_len(s) + str_len(short)
    for outer in 0..2 {
        for inner in 0..2 {
            total = total + str_byte_at(s, arg(0))
            if arg(1) == 1 { s = short; 0 } else { 0 }
        }
        s = short
    }
    total
}
"#;
    assert_backends_ok(&dir, nested, &["1", "0"], "419\n");
    assert_backends_ok(&dir, nested, &["1", "1"], "423\n");
    assert_backends_trap(&dir, nested, &["2", "0"], oob);
    assert_backends_trap(&dir, nested, &["2", "1"], oob);

    let shifted = r#"
fn main() i64 {
    mut a = "hello"
    mut b = a
    mut total = str_len(a)
    for i in 0..3 {
        total = total + str_byte_at(b, arg(0))
        b = a
        a = "hi"
    }
    total
}
"#;
    assert_backends_ok(&dir, shifted, &["1"], "312\n");
    assert_backends_trap(&dir, shifted, &["3"], oob);
}

#[test]
fn handler_writeback_changes_the_index_checked_by_the_caller() {
    let dir = TempDir::new();
    let source = r#"
effect Replace {
    op change(value i64) i64
}
fn main() i64 {
    let s = "hi"
    mut index = 0
    let n = str_len(s)
    handle {
        perform Replace::change(arg(0))
    } with {
        Replace::change(value) => { index = value; resume(0) }
    }
    n + str_byte_at(s, index)
}
"#;
    assert_backends_ok(&dir, source, &["1"], "107\n");
    assert_backends_trap(&dir, source, &["2"], "str_byte_at index out of bounds");
}

#[test]
fn non_dominating_branch_does_not_leak_length() {
    let dir = TempDir::new();
    let oob = "str_byte_at index out of bounds";

    // `str_len` only executes in the `then` branch; post-merge `str_byte_at` must not use it.
    let after_merge = r#"
fn main() i64 !io {
    let s = arg_at(1)
    let x = if arg(1) == 1 {
        str_len(s)
    } else {
        0
    }
    x + str_byte_at(s, arg(2))
}
"#;
    assert_backends_ok(&dir, after_merge, &["abc", "0", "2"], "99\n");
    assert_backends_ok(&dir, after_merge, &["abc", "1", "2"], "102\n");
    assert_backends_trap(&dir, after_merge, &["abc", "0", "3"], oob);
    assert_backends_trap(&dir, after_merge, &["abc", "1", "3"], oob);
    assert_backends_trap(&dir, after_merge, &["abc", "0", "-1"], oob);

    // Sibling branches: `then` computes `str_len`, `else` does not.
    let sibling = r#"
fn main() i64 !io {
    let s = arg_at(1)
    let idx = arg(2)
    if arg(1) == 1 {
        let n = str_len(s)
        if n > 0 { str_byte_at(s, idx) } else { 0 }
    } else {
        str_byte_at(s, idx)
    }
}
"#;
    assert_backends_ok(&dir, sibling, &["abc", "1", "0"], "97\n");
    assert_backends_ok(&dir, sibling, &["abc", "0", "0"], "97\n");
    assert_backends_trap(&dir, sibling, &["abc", "1", "3"], oob);
    assert_backends_trap(&dir, sibling, &["abc", "0", "3"], oob);

    // `str_len` inside a loop after `str_byte_at` does not dominate it.
    let post_use_in_loop = r#"
fn main() i64 !io {
    let s = arg_at(1)
    mut i = 0
    mut total = 0
    while i < 2 {
        total = total + str_byte_at(s, arg(1))
        let _n = str_len(s)
        i = i + 1
    }
    total
}
"#;
    assert_backends_ok(&dir, post_use_in_loop, &["ab", "1"], "196\n");
    assert_backends_trap(&dir, post_use_in_loop, &["ab", "2"], oob);
}

#[test]
fn inlined_helpers_and_large_loop_scan_match_in_jit_and_aot() {
    let dir = TempDir::new();
    let source = r#"
fn get_len(s str) i64 {
    str_len(s)
}

fn byte_at(s str, i i64) i64 {
    str_byte_at(s, i)
}

fn build_large(rounds i64) str {
    mut s = "abcd"
    mut r = 0
    while r < rounds {
        s = str_concat(s, s)
        r = r + 1
    }
    s
}

fn main() i64 {
    let s = build_large(arg(0))
    let n = get_len(s)
    mut i = 0
    mut sum = 0
    while i < n {
        sum = sum + byte_at(s, i)
        i = i + 1
    }
    sum
}
"#;
    // "abcd" = 97+98+99+100 = 394; 13 doublings -> 4 * 2^13 = 32768 bytes, sum = 394 * 8192 = 3227648.
    assert_backends_ok(&dir, source, &["13"], "3227648\n");
}

#[test]
fn loop_reassignment_with_per_iteration_len_and_debug_build() {
    let dir = TempDir::new();
    let oob = "str_byte_at index out of bounds";

    let loop_refresh = r#"
fn main() i64 {
    mut s = "init"
    mut i = 0
    mut total = 0
    while i < 2 {
        let t = if i == 0 { "hello" } else { "hi" }
        let n = str_len(t)
        s = t
        if n > 0 {
            total = total + str_byte_at(s, arg(0))
            0
        } else {
            0
        }
        i = i + 1
    }
    total
}
"#;
    assert_backends_ok(&dir, loop_refresh, &["1"], "206\n");
    assert_backends_trap(&dir, loop_refresh, &["3"], oob);

    // Debug build (unoptimized MIR with DWARF info) must also compile and run cleanly.
    let debug_src = r#"
fn sum_bytes(s str) i64 {
    let n = str_len(s)
    mut i = 0
    mut sum = 0
    while i < n {
        sum = sum + str_byte_at(s, i)
        i = i + 1
    }
    sum
}
fn main() i64 !io {
    sum_bytes(arg_at(1))
}
"#;
    dir.write("debug.sg", debug_src);
    let build = cli(
        &dir.0,
        &["build", "--debug", "debug.sg", "-o", "debug_prog"],
    );
    assert_success(&build);
    let out = run_binary(&dir.join("debug_prog"), &["abc"]);
    assert_success(&out);
    assert_eq!(stdout_str(&out), "294\n");
}
