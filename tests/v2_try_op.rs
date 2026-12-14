use sangc::v2::{
    cli::analyze,
    edit, format,
    mir::{MirInst, Terminator},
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

fn both(source: &str, expected: &str) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "sang-try-{}-{}",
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
    let formatted = success(cli(&["fmt", "main.sg"]));
    assert_eq!(
        format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
    fs::write(dir.join("main.sg"), formatted).unwrap();
    success(cli(&["build", "main.sg", "-o", "program"]));
    assert_eq!(
        success(Command::new(dir.join("program")).output().unwrap()),
        expected
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn result_and_option_example() {
    let source = include_str!("../examples/v2/error_prop.sg");
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    assert_eq!(format::format(&analysis.parsed), source);
    let info = edit::inspect(&analysis.hir, source, &analysis.parsed.cst);
    assert!(info.contains("sum:let0 type=i64 kind=try"));
    assert!(info.contains("sum:let0.value type=Result<i64, str> kind=call"));
    both(source, "42\n");
    both(
        &source
            .replace("\"16\"", "\"bad\"")
            .replace("product(2, 3)", "product(2, 0)"),
        "0\n",
    );
}

#[test]
fn generic_chain_evaluates_once_and_skips_later_arguments() {
    both(
        r#"
enum Maybe<T> { None, Some(T) }
enum Opt<T> { Some(T), None }
struct Pair { first i64, second i64 }
fn add(a, b i64) i64 { a + b }
fn flatten<T>(x Maybe<Maybe<T>>) Opt<T> { Opt::Some(x??) }
fn score(x Maybe<Maybe<Pair>>, divisor i64) Opt<i64> {
    mut calls = 0
    let n = flatten(if true { calls += 1; x } else { x })?.first.add(1 / divisor)
    Opt::Some(n + calls)
}
fn read(x Opt<i64>) i64 {
    match x { Opt::Some(n) => n, Opt::None => 1 }
}
fn main() i64 {
    let p = Pair { first: 38, second: 0 }
    read(score(Maybe::Some(Maybe::Some(p)), 1)) +
    read(score(Maybe::Some(Maybe<Pair>::None), 0)) +
    read(score(Maybe<Maybe<Pair>>::None, 0))
}"#,
        "42\n",
    );
}

#[test]
fn reversed_tags_and_different_success_layouts_preserve_aggregate_errors() {
    both(
        r#"
struct Problem { code i64, detail i64 }
enum Read { Err(Problem), Ok(i64) }
fn read(n i64) Read {
    if n > 0 { Read::Ok(n) } else { Read::Err(Problem { code: 19, detail: 2 }) }
}
fn add(a, b i64) Read { read(a + b) }
fn check(n i64) Result<bool, Problem> {
    Result<bool, Problem>::Ok(read(n)?.add(1)? > 0)
}
fn main() i64 {
    let x = match check(0) {
        Result::Err(e) => e.code * e.detail,
        _ => 0,
    }
    match check(3) {
        Result::Ok(b) => if b { x + 4 } else { 0 },
        _ => 0,
    }
}"#,
        "42\n",
    );
}

#[test]
fn nested_early_return_releases_only_live_buffers_in_reverse_order() {
    let source = r#"
enum R { Ok(i64), Err(i64) }
fn step(i, fail i64) R {
    if i == fail { R::Err(i) } else { R::Ok(i) }
}
fn run(fail i64) R {
    mut outer = buffer(1, 0)
    for i in 0..4 {
        let inner = buffer(1, i)
        let n = step(inner[0], fail)?
        let later = buffer(1, n)
        outer[0] += later[0]
    }
    R::Ok(outer[0])
}
fn main() i64 {
    let ok = match run(5) { R::Ok(n) => n, _ => 0 }
    match run(2) { R::Err(e) => ok * 10 + e, _ => 0 }
}"#;
    let mir = analyze(source).unwrap().mir;
    let run = mir.functions.iter().find(|f| f.name == "run").unwrap();
    let allocations: Vec<_> = run
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|inst| match inst {
            MirInst::BufferAlloc { dst, .. } => Some(*dst),
            _ => None,
        })
        .collect();
    assert_eq!(allocations.len(), 3);
    let frees: Vec<_> = run
        .blocks
        .iter()
        .filter(|b| matches!(b.terminator, Some(Terminator::Return { .. })))
        .map(|b| {
            b.instructions
                .iter()
                .filter_map(|inst| match inst {
                    MirInst::BufferFree { buffer } => Some(*buffer),
                    _ => None,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(frees.len(), 2);
    assert!(
        frees.contains(&vec![allocations[1], allocations[0]]),
        "{frees:?}"
    );
    assert!(frees.contains(&vec![allocations[0]]), "{frees:?}");
    both(source, "62\n");
}

#[test]
fn try_leaves_the_inner_handler_before_returning_to_the_caller() {
    both(
        r#"
effect Value { op get() i64 }
enum Opt { Some(i64), None }
fn read(x Opt) Opt {
    let n = handle {
        let a = perform Value::get()
        a + x?
    } with { Value::get() => resume(20) }
    Opt::Some(n)
}
fn main() i64 {
    handle {
        let a = match read(Opt::Some(1)) { Opt::Some(n) => n, _ => 0 }
        match read(Opt::None) {
            Opt::None => a + perform Value::get(),
            _ => 0,
        }
    } with { Value::get() => resume(21) }
}"#,
        "42\n",
    );
}

#[test]
fn invalid_operands_and_incompatible_returns_are_source_errors() {
    for (input, output, message) in [
        ("1", "R", "two-variant enum"),
        ("Extra::Ok(1)", "R", "two-variant enum"),
        ("Bad::Ok(1, 2)", "R", "two-variant enum"),
        ("BadNone::Some(1)", "Opt", "two-variant enum"),
        ("R::Ok(1)", "i64", "function returning"),
        ("R::Ok(1)", "Opt", "Ok(T)/Err(i64)"),
        ("Opt::None", "R", "Some(T)/None"),
        ("R::Err(1)", "Result<i64, str>", "Ok(T)/Err(i64)"),
    ] {
        let source = format!(
            "
enum R {{ Ok(i64), Err(i64) }}
enum Opt {{ Some(i64), None }}
enum Extra {{ Ok(i64), Err(i64), Other }}
enum Bad {{ Ok(i64, i64), Err(i64) }}
enum BadNone {{ Some(i64), None(i64) }}
fn test() {output} {{ {input}? }}
fn main() i64 {{ 0 }}"
        );
        let err = analyze(&source).err().expect("invalid ? accepted");
        assert!(
            err.message.contains("operator ?") && err.message.contains(message),
            "{err}"
        );
        assert!(source[err.span.unwrap()].contains('?'));
    }
}
