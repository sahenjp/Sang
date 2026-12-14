use sangc::v2::{
    cli::analyze,
    format,
    mir::MirInst,
    token::{lex, TokenKind},
};
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn both(source: &str, args: &[&str], expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-float-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("main.sg"), source).unwrap();
    let cli = |cmd: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir)
            .arg("v2")
            .args(cmd)
            .output()
            .unwrap()
    };
    let formatted = success(cli(&["fmt", "main.sg"]));
    assert_eq!(
        format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
    assert_eq!(
        success(cli(&[&["run", "main.sg", "--"], args].concat())),
        expected
    );
    fs::write(dir.join("main.sg"), formatted).unwrap();
    success(cli(&["build", "main.sg", "-o", "program"]));
    assert_eq!(
        success(
            Command::new(dir.join("program"))
                .args(args)
                .output()
                .unwrap()
        ),
        expected
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn decimals_do_not_consume_ranges_or_fields() {
    use TokenKind::*;
    let source = "0..n 1.x 3.14 -1.25 1.0e-5 2E+3 0.5.x";
    let tokens = lex(source);
    assert_eq!(
        tokens.iter().map(|t| t.text.as_str()).collect::<String>(),
        source
    );
    let kinds: Vec<_> = tokens
        .iter()
        .map(|t| t.kind)
        .filter(|k| !k.is_trivia())
        .collect();
    assert_eq!(
        kinds,
        [
            Int, DotDot, Ident, Int, Dot, Ident, Float, Minus, Float, Float, Float, Float, Dot,
            Ident
        ]
    );
    for literal in ["1e", "2.0E+", "3.0e-", "1.0e9999"] {
        assert!(analyze(&format!("fn main() i64 {{ {literal} as i64 }}")).is_err());
    }
}

#[test]
fn float_math_example() {
    both(include_str!("../examples/v2/float_math.sg"), &[], "10\n");
}

#[test]
fn recursive_calls_and_loop_division_keep_float_registers() {
    both(
        r#"
fn half(x f64, n i64) f64 {
    if n == 0 { x } else { half(x / 2.0, n - 1) }
}
fn sum(n i64, divisor f64) f64 {
    mut total f64 = 0.0
    for i in 0..n { total += i as f64 / divisor }
    total *= 4.0
    total -= 1.0
    total /= 2.0
    total
}
fn main() i64 {
    let x: f64 = sum(5, arg(0) as f64)
    (-half(x, 1) * 10.0) as i64
}
"#,
        &["2"],
        "-47\n",
    );
}

#[test]
fn mixed_aggregate_layouts_generics_and_field_updates() {
    both(
        r#"
struct Box<T> { value T }
struct Pair { on bool, a Box<f64>, b f64 }
enum Sample<T> { Empty, Item(i64, T, f64) }
fn id<T>(x T) T { let y T = x; y }
fn wrap(p Pair) Sample<Box<f64>> {
    Sample::Item(id(2), p.a, p.b)
}
fn main() i64 {
    mut p = Pair { on: true, a: Box<f64> { value: id<f64>(3.5) }, b: -1.25 }
    let saved = wrap(p)
    p.a.value += 1.0
    p.b = id(0.5)
    let x = match saved {
        Sample::Item(n, boxed, b) => n as f64 * (boxed.value - b),
        Sample::Empty => 0.0
    }
    if p.on { ((x + p.a.value + p.b) * 2.0) as i64 } else { 0 }
}
"#,
        &[],
        "29\n",
    );
}

#[test]
fn folding_preserves_negative_zero_nan_and_saturating_casts() {
    let source = r#"
fn negative_zero() f64 { -(1.0 - 1.0) }
fn main() i64 {
    if 0.0 / 0.0 != 0.0 / 0.0 {
        if 1.0 / -0.0 < 0.0 { (1.0 / 0.0) as i64 } else { 1 }
    } else { 2 }
}
"#;
    let program = analyze(source).unwrap().mir;
    let instructions = |name: &str| {
        program
            .functions
            .iter()
            .find(|f| f.name == name)
            .unwrap()
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .collect::<Vec<_>>()
    };
    assert!(
        matches!(instructions("negative_zero").as_slice(), [MirInst::FloatConst { value, .. }] if value.to_bits() == (-0.0f64).to_bits())
    );
    assert!(matches!(
        instructions("main").as_slice(),
        [MirInst::Const {
            value: i64::MAX,
            ..
        }]
    ));
    both(source, &[], "9223372036854775807\n");
}

#[test]
fn runtime_nan_comparisons_signed_zero_and_casts() {
    both(
        r#"
fn main() i64 {
    let z = arg(0) as f64
    let inf = 1.0 / z
    let nan = inf * 0.0
    mut score = nan as i64
    if nan == nan { score += 1 } else { score += 0 }
    if nan != nan { score += 2 } else { score += 0 }
    if nan < z { score += 4 } else { score += 0 }
    if nan <= z { score += 8 } else { score += 0 }
    if nan > z { score += 16 } else { score += 0 }
    if nan >= z { score += 32 } else { score += 0 }
    if 1.0 / -z < z { score += 64 } else { score += 0 }
    if 1.0 / (-z + 0.0) > z { score += 128 } else { score += 0 }
    if inf as i64 == 9223372036854775807 { score += 256 } else { score += 0 }
    if -inf as i64 == -9223372036854775808 { score += 512 } else { score += 0 }
    score
}
"#,
        &["0"],
        "962\n",
    );
}

#[test]
fn mixed_operands_annotations_and_invalid_casts_are_rejected() {
    for (body, reason) in [
        ("1 + 0.5", "operands differ: i64 and f64"),
        ("1.0 == 1", "operands differ: f64 and i64"),
        ("let x f64 = 1; 0", "binding x expects f64, got i64"),
        (
            "mut x f64 = 1.0; x += 1; 0",
            "assignment to x expects f64, got i64",
        ),
        ("1.0 % 0.5", "remainder expects i64"),
        ("true as f64", "as f64 expects i64"),
        ("take(1)", "take argument 1 expects f64, got i64"),
        ("1.0", "main returns i64, got f64"),
    ] {
        let source = format!("fn take(x f64) i64 {{ x as i64 }} fn main() i64 {{ {body} }}");
        let error = analyze(&source).err().expect("invalid source accepted");
        assert!(error.message.contains(reason), "{body}: {}", error.message);
    }
}

#[test]
fn casts_preserve_grouping_in_formatted_and_patched_source() {
    use sangc::v2::edit::{patch_preview, revision};
    let source = "fn main() i64 { if true { -1.0 } else { 0.0 } as i64 }";
    let analysis = analyze(source).unwrap();
    let formatted = format::format(&analysis.parsed);
    assert!(formatted.contains("} as i64"), "{formatted}");
    let source = "fn main() i64 { -1.0 as i64 }";
    let preview = patch_preview(
        source,
        "main:tail.x.x",
        &revision(source),
        "2 as f64",
        &analyze(source).unwrap().hir,
        |candidate| analyze(candidate).map(|_| ()),
    )
    .unwrap();
    assert_eq!(preview, "fn main() i64 { -(2 as f64) as i64 }");

    let chain = " as f64 as i64".repeat(129);
    let error = analyze(&format!("fn main() i64 {{ 1{chain} }}"))
        .err()
        .unwrap();
    assert!(error
        .message
        .contains("expression nesting exceeds 256 levels"));
}

#[test]
fn abort_propagates_through_a_recursive_float_return() {
    both(
        r#"
effect Fail { op fail(code i64) i64 }
fn descend(n i64) f64 !Fail {
    if n == 0 { (perform Fail::fail(42)) as f64 } else { descend(n - 1) + 1.0 }
}
fn main() i64 {
    handle { descend(2) as i64 + 100 } with { Fail::fail(code) => code }
}
"#,
        &[],
        "42\n",
    );
}
