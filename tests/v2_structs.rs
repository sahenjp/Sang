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
        "sang-structs-{}-{}",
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
fn point_example() {
    both(include_str!("../examples/v2/struct_point.sg"), "50\n");
}

#[test]
fn values_are_independent_across_bindings_calls_and_loop_iterations() {
    both(
        r#"
struct Point { x i64, y i64 }
fn shift(p Point, delta i64) Point {
    mut q = p
    q.x = q.x + delta
    q
}
fn main() i64 {
    mut p = Point { y: 2, x: 1 }
    let before = p
    mut q = p
    p.x = 5
    for i in 0..3 {
        q = shift(q, p.x)
        p.y = p.y + 1
    }
    before.x * 1000 + before.y * 100 + q.x * 10 + q.y + p.y
}"#,
        "1367\n",
    );
}

#[test]
fn nested_forward_layouts_branches_and_recursive_returns() {
    both(
        r#"
struct Rect { a Point, b Point, visible bool }
fn step(r Rect, n i64) Rect {
    if n == 0 { r } else {
        mut t = r
        t.b.x = t.b.x + 1
        step(t, n - 1)
    }
}
struct Point { x i64, y i64, }
fn main() i64 {
    let z = Point { x: 1, y: 2 }
    mut r = Rect { visible: 1 < 2, b: z, a: z }
    r.a = step(r, 3).b
    r.b.y = 6
    if r.visible { r.a.x * 10 + r.b.y } else { 0 }
}"#,
        "46\n",
    );
}

#[test]
fn large_struct_copies_outlive_local_buffers() {
    both(
        r#"
struct Row { a i64, b i64, c i64, d i64 }
struct Grid { top Row, bottom Row, ready bool }
fn grid(n i64) Grid {
    let xs = buffer(4, n)
    let row = Row { a: xs[0], b: xs[1], c: xs[2], d: xs[3] }
    Grid { top: row, bottom: row, ready: n == 5 }
}
fn main() i64 {
    mut g = grid(5)
    let snapshot = g
    g.bottom.d = 7
    g.ready = 1 == 2
    if snapshot.ready == g.ready { 0 } else { snapshot.bottom.d * 10 + g.bottom.d }
}"#,
        "57\n",
    );
}

#[test]
fn evaluation_order_and_mutable_argument_snapshots() {
    both(
        r#"
struct Pair { x i64, y i64 }
fn pack(p Pair, n i64) i64 { p.x * 100 + p.y * 10 + n }
fn main() i64 {
    mut i = 0
    mut p = Pair {
        y: if i == 0 { i = 2; 1 } else { 0 }
        x: i
    }
    pack(p, if i == 2 { p.x = 9; 3 } else { 4 })
}"#,
        "213\n",
    );
}

#[test]
fn diagnostics_reject_invalid_structs_before_codegen() {
    for (body, message) in [
        ("Point { x: 1 }.x", "missing field y"),
        ("Point { x: 1, z: 0 }.x", "unknown field z"),
        ("Point { x: 1, x: 2 }.x", "duplicate field x"),
        (
            "Point { x: 1 == 2, y: 2 }.x",
            "field Point.x expects i64, got bool",
        ),
        ("let p = Point { x: 1, y: 2 }; p.z", "unknown field z"),
        (
            "let p = Point { x: 1, y: 2 }; p.x = 30; p.x",
            "immutable binding p",
        ),
        (
            "mut p = Point { x: 1, y: 2 }; p.x = 2 < 3; p.x",
            "assignment to p.x expects i64, got bool",
        ),
        ("Point { x: 1, y: 2 } + 1", "operands differ: Point and i64"),
        (
            "let b = buffer(1, 0); Point { x: b, y: 2 }.x",
            "field Point.x expects i64, got i64 buffer",
        ),
        (
            "mut p = Point { x: 1, y: 2 }; p.z = 3; p.x",
            "unknown field z",
        ),
        ("1.x", "field access expects a struct"),
        ("Unknown { x: 1 }.x", "unknown struct Unknown"),
        ("Point { x: 1 y: 2 }.x", "comma or newline"),
    ] {
        let source = format!("struct Point {{ x i64, y i64 }} fn main() i64 {{ {body} }}");
        let err = analyze(&source).err().expect("invalid struct accepted");
        assert!(err.message.contains(message), "{body}: {err}");
        assert!(err.span.is_some());
    }
    for (defs, message) in [
        ("struct X { x i64, x i64 }", "duplicate field"),
        ("struct X { a i64 } struct X { b i64 }", "duplicate struct"),
        ("struct X { x Y } struct Y { y X }", "recursive struct"),
        ("struct X { z Missing }", "unknown type Missing"),
        ("struct X { xs [i64] }", "borrowed slices"),
        (
            "struct X { a i64 } struct Y { a i64 } fn bad(x X) Y { x }",
            "returns Y, got X",
        ),
        (
            "struct X { a i64 } fn bad(x X) i64 { x.a = 2; x.a }",
            "immutable binding x",
        ),
    ] {
        let source = format!("{defs} fn main() i64 {{ 0 }}");
        let err = analyze(&source).err().expect("invalid definition accepted");
        assert!(err.message.contains(message), "{defs}: {err}");
    }
}

#[test]
fn lossless_cst_formatter_and_structural_editing() {
    let source =
        "struct P {x i64 // first\ny i64}\nfn main() i64 {mut p=P{x:-1\ny:2}\np.x=p.y\np.x}";
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    let formatted = format::format(&analysis.parsed);
    let formatted_analysis = analyze(&formatted).unwrap();
    assert_eq!(format::format(&formatted_analysis.parsed), formatted);
    assert_eq!(formatted.matches("// first").count(), 1);
    let info = edit::inspect(&analysis.hir, source, &analysis.parsed.cst);
    assert!(info.contains("main:let0 type=P kind=struct"));
    assert!(info.contains("main:tail type=i64 kind=field"));
    let patched = edit::patch_preview(
        source,
        "main:let0.field_y",
        &edit::revision(source),
        "42",
        &analysis.hir,
        |s| analyze(s).map(|_| ()),
    )
    .unwrap();
    assert_eq!(patched, source.replace("y:2", "y:42"));
}

#[test]
fn empty_structs_and_loop_bounds_do_not_confuse_block_parsing() {
    both(
        r#"
struct Empty {}
fn count(e Empty) i64 { 3 }
fn main() i64 {
    let n = count(Empty {})
    for i in 0..n {}
    mut p = Point { x: 0 }
    while p.x < count(Empty {}) { p.x = p.x + 1 }
    p.x
}
struct Point { x i64 }
"#,
        "3\n",
    );
}

#[test]
fn rejects_exponential_layout_growth() {
    let mut source = String::from("struct S0 { x i64 } ");
    for i in 1..=11 {
        source.push_str(&format!("struct S{i} {{ a S{}, b S{} }} ", i - 1, i - 1));
    }
    source.push_str("fn main() i64 { 0 }");
    assert!(analyze(&source)
        .err()
        .unwrap()
        .message
        .contains("word limit"));
}
