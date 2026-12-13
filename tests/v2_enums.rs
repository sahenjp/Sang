use sangc::v2::{cli::analyze, edit, format};
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn both(source: &str, expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-enums-{}-{}",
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
    assert_eq!(success(cli(&["run", "main.sg"])), expected);
    success(cli(&["build", "main.sg", "-o", "program"]));
    assert_eq!(
        success(Command::new(dir.join("program")).output().unwrap()),
        expected
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn shape_example_uses_one_tag_and_largest_payload() {
    let source = include_str!("../examples/v2/enum_match.sg");
    let analysis = analyze(source).unwrap();
    let shape = &analysis.hir.structs.layouts[0];
    assert_eq!(shape.words, 3);
    assert_eq!(shape.variants[1].payload[1].0, 2);
    both(source, "42\n");
}

#[test]
fn wildcard_single_evaluation_and_lazy_arms() {
    both(
        r#"
enum Choice { Skip, Pair(i64, i64), Stop }
fn score(c Choice) i64 {
    match c {
        Choice::Pair(_, n) => n,
        _ => -1,
    }
}
fn main() i64 {
    mut n = 0
    let result = match Choice::Pair(if n == 0 { n = 1; 4 } else { 0 }, n) {
        Choice::Stop => 1 / 0,
        Choice::Pair(a, b) => a * 10 + b,
        Choice::Skip => 0,
    }
    result * 10 + score(Choice::Skip) + score(Choice::Pair(7, 2)) + score(Choice::Stop)
}"#,
        "410\n",
    );
}

#[test]
fn nested_values_survive_calls_returns_reassignment_and_loops() {
    both(
        r#"
struct Box { value Outer }
enum Outer { Some(Inner, bool), None }
enum Inner { Point(Point, i64), Empty }
struct Point { x i64, y i64 }
fn count(o Outer, n i64) Outer {
    if n == 0 { o } else { count(o, n - 1) }
}
fn main() i64 {
    let p = Point { x: 3, y: 4 }
    mut holder = Box { value: Outer::Some(Inner::Point(p, 5), 2 < 3) }
    let snapshot = holder.value
    for i in 0..3 {
        holder.value = match holder.value {
            Outer::Some(_, _) => Outer::None,
            Outer::None => count(snapshot, i),
        }
    }
    let delta = match holder.value { Outer::None => 1, _ => 0 }
    match count(snapshot, 4) {
        Outer::None => 0,
        Outer::Some(inner, flag) => match inner {
            Inner::Empty => 0,
            Inner::Point(q, z) => if flag { q.x * 100 + q.y * 10 + z + delta } else { 0 },
        },
    }
}"#,
        "346\n",
    );
}

#[test]
fn mutable_enum_arguments_and_payloads_are_snapshots() {
    both(
        r#"
enum Item { None, Pair(i64, i64) }
fn sum(item Item, delta i64) i64 {
    match item {
        Item::Pair(a, b) => a + b + delta,
        Item::None => 0,
    }
}
fn main() i64 {
    mut item = Item::Pair(20, 21)
    sum(item, match item {
        Item::None => 0,
        Item::Pair(a, b) => { item = Item::None; b - a },
    })
}"#,
        "42\n",
    );
}

#[test]
fn arm_local_buffers_and_unit_results() {
    both(
        r#"
enum Flag { Off, On }
fn main() i64 {
    mut out = buffer(1, 0)
    for i in 0..4 {
        let f = if i == 0 { Flag::Off } else { Flag::On }
        match f {
            Flag::On => {
                let xs = buffer(2, i)
                out[0] = out[0] + xs[1]
            },
            Flag::Off => { out[0] = 10 },
        }
    }
    out[0]
}"#,
        "16\n",
    );
}

#[test]
fn exhaustive_match_requires_every_variant_or_a_wildcard() {
    for arms in ["", "E::A => 1", "E::B(n) => n"] {
        let source = format!("enum E {{ A, B(i64) }} fn main() i64 {{ match E::A {{ {arms} }} }}");
        let err = analyze(&source).err().expect("incomplete match accepted");
        assert!(
            err.message.contains("non-exhaustive match: missing E::"),
            "{err}"
        );
        assert!(err.span.is_some());
    }
    both(
        "enum E { A } fn main() i64 { match E::A { _ => 12 } }",
        "12\n",
    );
}

#[test]
fn rejects_invalid_patterns_and_values() {
    for (body, expected) in [
        ("E::Z", "unknown variant E::Z"),
        ("NotE::A", "unknown enum NotE"),
        ("E::A(1)", "expects 0 payload"),
        ("E::B", "expects 1 payload"),
        ("E::B(1 == 2)", "argument 1 expects i64, got bool"),
        ("E {}", "unknown struct E"),
        ("E::A == E::A", "operator does not accept E"),
        ("match 1 { _ => 2 }", "match expects an enum"),
        (
            "match E::A { Other::A => 1, _ => 2 }",
            "pattern expects E, got Other",
        ),
        ("match E::A { E::Z => 1, _ => 2 }", "unknown variant"),
        ("match E::A { E::B => 1, _ => 2 }", "expects 1 payload"),
        (
            "match E::A { E::A => 1, E::A => 2, _ => 3 }",
            "duplicate match arm",
        ),
        ("match E::A { _ => 1, E::A => 2 }", "unreachable"),
        ("match E::A { E::A => 1, _ => 1 == 1 }", "match arms differ"),
        ("match E::A { E::B(n) => n, _ => n }", "unknown variable n"),
        (
            "match E::A { E::B(n) => { n = 2; n }, _ => 0 }",
            "immutable binding n",
        ),
        (
            "match E::A { E::C(x, x) => x, _ => 0 }",
            "duplicate binding x",
        ),
        (
            "let b = buffer(1, 0); match E::A { _ => b }",
            "match arms cannot produce",
        ),
    ] {
        let source = format!(
            "enum E {{ A, B(i64), C(i64, i64) }} enum Other {{ A }} fn main() i64 {{ {body} }}"
        );
        let err = analyze(&source).err().expect("invalid enum use accepted");
        assert!(err.message.contains(expected), "{body}: {err}");
        assert!(err.span.is_some());
    }
}

#[test]
fn rejects_invalid_definitions() {
    for (defs, expected) in [
        ("enum E {}", "at least one variant"),
        ("enum E { A, A(i64) }", "duplicate variant"),
        ("enum E { A } enum E { B }", "duplicate enum"),
        ("struct E {} enum E { A }", "duplicate enum"),
        ("enum E { A([i64]) }", "borrowed slices"),
        ("enum E { A(NoSuchType) }", "unknown type"),
        ("enum E { A(E) }", "recursive enum"),
        ("enum E { A(S) } struct S { e E }", "recursive"),
    ] {
        let source = format!("{defs} fn main() i64 {{ 0 }}");
        let err = analyze(&source).err().expect("invalid enum accepted");
        assert!(err.message.contains(expected), "{defs}: {err}");
    }
}

#[test]
fn formatting_and_structural_edits_reach_payloads_and_arms() {
    let source =
        "enum E{A\nB(i64)} fn main()i64{match E::B(2){E::A=>-1 // empty\nE::B(n)=>{let x=n\nx+2}}}";
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    let formatted = format::format(&analysis.parsed);
    assert_eq!(
        format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
    assert!(formatted.contains("E::A => -1 // empty"));
    let info = edit::inspect(&analysis.hir, source, &analysis.parsed.cst);
    assert!(info.contains("main:tail type=i64 kind=match"));
    assert!(info.contains("main:tail.value type=E kind=variant"));
    for (id, expected) in [
        ("main:tail.value.arg0", source.replace("B(2)", "B(42)")),
        ("main:tail.arm1.tail.r", source.replace("x+2", "x+42")),
    ] {
        let patched = edit::patch_preview(
            source,
            id,
            &edit::revision(source),
            "42",
            &analysis.hir,
            |s| analyze(s).map(|_| ()),
        )
        .unwrap();
        assert_eq!(patched, expected);
    }
}
