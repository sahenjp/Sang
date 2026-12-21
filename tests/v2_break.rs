use sangc::v2::{
    cli::analyze,
    mir::{MirInst, Terminator},
    syntax::{self, BinOp},
};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

impl Source {
    fn new(text: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-break-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("main.sg"), text).unwrap();
        Self(dir)
    }

    fn cli(&self, action: &str, args: &[&str]) -> String {
        success(
            Command::new(env!("CARGO_BIN_EXE_sangc"))
                .current_dir(&self.0)
                .args(["v2", action, "main.sg"])
                .args(args)
                .output()
                .unwrap(),
        )
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn both(text: &str, expected: i64) {
    let source = Source::new(text);
    let expected = format!("{expected}\n");
    assert_eq!(source.cli("run", &[]), expected);
    source.cli("build", &["-o", "program"]);
    assert_eq!(
        success(Command::new(source.0.join("program")).output().unwrap()),
        expected
    );
}

fn rejects(text: &str, reason: &str) {
    let error = analyze(text).err().expect("expected rejection");
    assert!(error.message.contains(reason), "{text}: {}", error.message);
}

#[test]
fn while_retests_condition_and_break_skips_rest() {
    both(
        r#"fn main() i64 {
        mut i = 0
        mut s = 0
        while i < 10 {
            i += 1
            if i == 2 { continue }
            if i == 5 { break; }
            s = s * 10 + i
        }
        s
    }"#,
        134,
    );
}

#[test]
fn for_continue_advances_once_and_break_skips_increment() {
    both(
        r#"fn main() i64 {
        mut visits = 0
        mut s = 0
        for i in 2..9 {
            visits += 1
            if visits > 9 { break }
            if i == 3 { continue; }
            if i == 5 { continue }
            if i == 7 { break }
            s = s * 10 + i
        }
        s * 10 + visits
    }"#,
        2466,
    );
}

#[test]
fn nested_loops_keep_each_others_targets_and_owners() {
    both(
        r#"fn main() i64 {
        mut outer = buffer(1, 1)
        for i in 0..4 {
            mut row = buffer(1, i)
            mut j = 0
            while j < 6 {
                j += 1
                if j == 2 { continue }
                if j == 4 { break }
                row[0] = row[0] + j
            }
            if i == 1 { continue }
            outer[0] = outer[0] + row[0]
            if i == 2 { break }
        }
        outer[0]
    }"#,
        11,
    );
}

#[test]
fn each_exit_frees_nested_buffers_in_reverse_order() {
    let text = r#"fn main() i64 {
        mut sum = 0
        for n in 0..1000 {
            for i in 0..5 {
                let a = buffer(8, i)
                if i == 1 {
                    let b = buffer(8, a[0])
                    sum += b[0]
                    continue
                }
                if i == 2 {
                    let c = buffer(8, a[0])
                    sum += c[0]
                    break
                }
                sum += a[0]
            }
        }
        sum
    }"#;
    let analysis = analyze(text).unwrap();
    let blocks = &analysis.mir.functions[0].blocks;
    let mut pairs = 0;
    for block in blocks {
        if let [.., MirInst::BufferFree { buffer: inner }, MirInst::BufferFree { buffer: outer }] =
            block.instructions.as_slice()
        {
            assert!(block
                .instructions
                .iter()
                .any(|inst| matches!(inst, MirInst::BufferAlloc { dst, .. } if dst == inner)));
            assert_ne!(inner, outer);
            pairs += 1;
        }
    }
    assert_eq!(pairs, 2);
    both(text, 3000);
}

#[test]
fn match_arms_can_both_leave_the_iteration() {
    both(
        r#"enum Step { Skip, Stop }
    fn main() i64 {
        mut count = 0
        for i in 0..8 {
            let a = buffer(1, i)
            count += 1
            let step = if a[0] < 3 { Step::Skip } else { Step::Stop }
            match step {
                Step::Skip => { continue },
                Step::Stop => { break },
            }
        }
        count
    }"#,
        4,
    );
}

#[test]
fn direct_loop_exits_need_no_fallthrough() {
    both(
        r#"fn main() i64 {
        mut n = 0
        while true { n += 1; break }
        for i in 1..4 { n += i; continue }
        n
    }"#,
        7,
    );
}

#[test]
fn loop_control_is_local_to_the_function_and_ends_the_block() {
    for keyword in ["break", "continue"] {
        let outside = format!("{keyword} outside a loop");
        rejects(&format!("fn main() i64 {{ {keyword}; 0 }}"), &outside);
        rejects(
            &format!("fn main() i64 {{ while true {{ let f = fn() i64 {{ {keyword}; 1 }} }} 0 }}"),
            &outside,
        );
        for rest in ["1", "let a = 1;"] {
            rejects(
                &format!("fn main() i64 {{ while true {{ {keyword}; {rest} }} 0 }}"),
                "unreachable code",
            );
        }
        rejects(
            &format!("fn main() i64 {{ while true {{ if true {{ {keyword} }} else {{ 1 }} }} 0 }}"),
            "if branches differ",
        );
    }
}

#[test]
fn handler_boundaries_and_arms_reject_loop_control() {
    for keyword in ["break", "continue"] {
        rejects(
            &format!(
                "effect E {{ op ask() i64 }}
            fn main() i64 {{ while true {{
                handle {{ {keyword}; 0 }} with {{ E::ask() => 1 }}
            }} 0 }}"
            ),
            "cannot cross a handle block",
        );
        rejects(
            &format!(
                "effect E {{ op ask() i64 }}
            fn main() i64 {{
                handle {{ perform E::ask() }} with {{
                    E::ask() => {{ while true {{ {keyword} }} 1 }}
                }}
            }}"
            ),
            "inside a handler arm",
        );
    }
}

#[test]
fn loop_inside_handle_keeps_handler_active() {
    both(
        r#"effect E { op ask() i64 }
    fn main() i64 {
        handle {
            for i in 0..5 {
                if i == 0 { continue }
                break
            }
            perform E::ask() + 2
        } with { E::ask() => resume(40) }
    }"#,
        42,
    );
}

#[test]
fn conditional_break_prevents_affine_reduction() {
    let text = r#"fn main() i64 {
        mut acc = 0
        for i in 0..100 {
            if i == 7 { break }
            acc += 3 * i + 2
        }
        acc
    }"#;
    let analysis = analyze(text).unwrap();
    let blocks = &analysis.mir.functions[0].blocks;
    assert!(blocks.iter().enumerate().any(|(index, block)|
        matches!(block.terminator, Some(Terminator::Jump { target, .. }) if target < index)));
    assert!(!blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .any(|inst| matches!(inst, MirInst::Binary { op: BinOp::Rem, .. })));
    both(text, 77);
}

#[test]
fn lossless_cst_canonical_format_and_patch_keep_expression_ids() {
    let text = "fn main() i64 {mut n=0;for i in 0..6 {if i==1 {continue // skip\n}\nif i==3 {break;}\nn+=2} n}\n";
    assert_eq!(syntax::parse(text).unwrap().cst.source_text(), text);
    let source = Source::new(text);
    let formatted = source.cli("fmt", &[]);
    assert!(formatted.contains("continue; // skip"), "{formatted}");
    assert!(formatted.contains("break;"), "{formatted}");
    let canonical = Source::new(&formatted);
    assert_eq!(canonical.cli("fmt", &[]), formatted);
    let id = "main:for0.body.assign0.r";
    for file in [&source, &canonical] {
        let inspected = file.cli("inspect", &[]);
        assert!(inspected.contains(&format!("expr {id} type=i64")));
        let revision = inspected
            .lines()
            .find_map(|line| line.strip_prefix("revision: "))
            .unwrap();
        let patched = file.cli("patch", &[id, revision, "5"]);
        assert_eq!(Source::new(&patched).cli("run", &[]), "10\n");
    }
}
