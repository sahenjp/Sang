use sangc::v2::{cli::analyze, format};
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
        "sang-generics-{}-{}",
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
fn generics_example_runs_identically_in_the_jit_and_a_built_binary() {
    both(include_str!("../examples/v2/generics.sg"), "240\n");
}

#[test]
fn one_enum_instantiates_separately_per_type_argument() {
    both(
        r#"
enum Maybe<T> { Some(T), None }
fn unwrap_i64(m Maybe<i64>, fallback i64) i64 {
    match m { Maybe::Some(v) => v, Maybe::None => fallback }
}
fn unwrap_bool(m Maybe<bool>, fallback bool) bool {
    match m { Maybe::Some(v) => v, Maybe::None => fallback }
}
fn main() i64 {
    let a = Maybe::Some(7)
    let b = Maybe::Some(true)
    let c = Maybe<i64>::None
    let d = Maybe<bool>::None
    let n = unwrap_i64(a, 0) + unwrap_i64(c, 1)
    let f = unwrap_bool(b, false) == unwrap_bool(d, true)
    if f { n + 32 } else { 0 }
}"#,
        "40\n",
    );
}

#[test]
fn generic_bodies_may_name_their_own_parameters_in_nested_types() {
    both(
        r#"
struct Box<T> { val T }
struct Pair<A, B> { first A, second B }
fn swap<A, B>(p Pair<A, B>) Pair<B, A> { Pair<B, A> { first: p.second, second: p.first } }
fn main() i64 {
    let p = Pair<i64, bool> { first: 4, second: 5 < 6 }
    let q = swap(p)
    let nested = Box<Box<Pair<bool, i64>>> { val: Box<Pair<bool, i64>> { val: q } }
    let t = nested.val.val
    if t.first { t.second * 10 + 5 } else { 0 }
}"#,
        "45\n",
    );
}

#[test]
fn inference_and_explicit_arguments_share_one_instantiation() {
    both(
        r#"
fn id<T>(x T) T { x }
fn twice<T>(x T) T { id(id(x)) }
fn pick<T>(flag bool, a T, b T) T { if flag { a } else { b } }
fn main() i64 {
    let n = id(21) + twice(1)
    let f = id(true) == id(false)
    if f { 0 } else { n + pick(1 < 2, 20, 0) }
}"#,
        "42\n",
    );
}

#[test]
fn mutable_generic_struct_fields_work_through_monomorphized_bodies() {
    both(
        r#"
struct Counter<T> { value T, step T }
fn advance<T>(c Counter<T>, delta T) Counter<T> {
    mut next = c
    next.value = next.value + delta
    next
}
fn main() i64 {
    mut c = Counter<i64> { value: 0, step: 1 }
    for i in 0..4 { c = advance(c, c.step) }
    c.value
}"#,
        "4\n",
    );
}

#[test]
fn slice_parameters_stay_borrowed_through_generic_helpers() {
    both(
        r#"
fn width<T>(xs T) i64 { len(xs) }
fn sum(xs [i64]) i64 { width(xs) + xs[0] }
fn main() i64 {
    let b = buffer(4, 2)
    sum(b)
}"#,
        "6\n",
    );
}

#[test]
fn formatter_keeps_generic_brackets_and_the_cst_stays_lossless() {
    let source = "// generics\nfn id<T>(x T) T { x }\nstruct Box<T> { val T }\nenum Maybe<T> { Some(T), None }\nfn main() i64 {\n  let b = Box<i64> { val: id(3) }\n  let m = Maybe::Some(b.val)\n  match m { Maybe::Some(v) => v, Maybe::None => 0 }\n}\n";
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    let formatted = format::format(&analysis.parsed);
    assert!(formatted.contains("fn id<T>(x T) T {"));
    assert!(formatted.contains("struct Box<T> {"));
    assert!(formatted.contains("enum Maybe<T> {"));
    assert!(formatted.contains("Box<i64>"));
    let again = analyze(&formatted).unwrap();
    assert_eq!(format::format(&again.parsed), formatted);
}

#[test]
fn diagnostics_reject_invalid_generic_use() {
    for (source, message) in [
        (
            "struct Box<T> { val T } fn main() i64 { let b = Box<i64> { val: true }\n b.val }",
            "field Box<i64>.val expects i64, got bool",
        ),
        (
            "fn id<T>(x T) T { x } fn main() i64 { id(1, 2) }",
            "id expects 1 arguments, got 2",
        ),
        (
            "fn id<T>(x T) T { x } fn main() i64 { id<i64, bool>(1) }",
            "id expects 1 type arguments, got 2",
        ),
        (
            "fn add<T>(a T, b T) T { a + b } fn main() i64 { add(1, true) }",
            "conflicting type arguments for T: i64 and bool",
        ),
        (
            "fn make<T>(x i64) i64 { x } fn main() i64 { make(1) }",
            "cannot infer type arguments for make: T is unbound",
        ),
        (
            "enum Maybe<T> { Some(T), None } fn main() i64 { let n = Maybe::None\n 0 }",
            "cannot infer type arguments for Maybe: T is unbound",
        ),
        (
            "struct Box<T> { val T } fn f(b Box) i64 { 0 } fn main() i64 { 0 }",
            "type Box needs type arguments",
        ),
        (
            "fn main() i64 { Box<i64> { val: 1 }.val }",
            "type Box is not generic",
        ),
        (
            "struct Pair<A, B> { first A, second B } fn main() i64 { let p = Pair<i64> { first: 1, second: 2 }\n p.first }",
            "Pair expects 2 type arguments, got 1",
        ),
        (
            "fn id<T>(x T) T { x } fn f(x i64) i64 { x } fn main() i64 { f<i64>(id(1)) }",
            "function f is not generic",
        ),
        (
            "enum Maybe<T> { Some(T), None } fn main() i64 { let m = Maybe::Some(1)\n match m { Maybe::Nope => 1, _ => 0 } }",
            "unknown variant Maybe<i64>::Nope",
        ),
        (
            "enum Maybe<T> { Some(T), None } enum Other<T> { Some(T), None } fn f(m Maybe<i64>) i64 { match m { Other::Some(v) => v, _ => 0 } } fn main() i64 { f(Maybe::Some(1)) }",
            "match pattern expects Maybe<i64>, got Other",
        ),
        (
            "struct Box<T> { val Missing } fn main() i64 { let b = Box<i64> { val: 1 }\n b.val }",
            "unknown type Missing",
        ),
        (
            "fn plus<T>(x T) T { x + x } fn main() i64 { if plus(true) == plus(true) { 1 } else { 0 } }",
            "arithmetic expects i64 operands",
        ),
        (
            "fn first<T>(xs T) T { xs } fn main() i64 { let b = buffer(1, 0)\n first(b) }",
            "cannot instantiate first with an owned i64 buffer",
        ),
        (
            "fn id<T>(x T) T { x } fn sum(xs [i64]) i64 { id(xs)[0] } fn main() i64 { let b = buffer(1, 0)\n sum(b) }",
            "cannot return a borrowed slice",
        ),
    ] {
        let err = analyze(source).err().expect("invalid generics accepted");
        assert!(err.message.contains(message), "{source}: {err}");
        assert!(err.span.is_some());
    }
}

#[test]
fn diagnostics_reject_invalid_generic_declarations() {
    for (source, message) in [
        (
            "fn f<T, T>(x T) T { x } fn main() i64 { f(1) }",
            "duplicate generic parameter T",
        ),
        (
            "fn f<T>(x T) T { x } fn f(x i64) i64 { x } fn main() i64 { f(1) }",
            "duplicate function f",
        ),
        ("fn main<T>() i64 { 1 }", "main cannot be generic"),
        (
            r#"extern "C" fn labs<T>(x T) i64; fn main() i64 { 0 }"#,
            "extern function cannot be generic",
        ),
        (
            "struct Box<T> { val T } struct Box { val i64 } fn main() i64 { 0 }",
            "duplicate struct Box",
        ),
        (
            "enum Maybe<T> { Some(T), Some(T) } fn main() i64 { 0 }",
            "duplicate variant",
        ),
        (
            "struct Box<T> { xs [i64] } fn main() i64 { let b = Box<i64> { xs: 1 }\n b.xs }",
            "borrowed slices",
        ),
    ] {
        let err = analyze(source).err().expect("invalid declaration accepted");
        assert!(err.message.contains(message), "{source}: {err}");
        assert!(err.span.is_some());
    }
}

#[test]
fn instantiation_limits_bound_recursive_layouts_and_bodies() {
    let recursive_type = "struct N<T> { next N<T> }\nfn wrap(n N<i64>) N<i64> { N<i64> { next: n } }\nfn main() i64 { 0 }";
    let err = analyze(recursive_type).err().unwrap();
    assert!(
        err.message
            .contains("recursive generic type involving N<i64>"),
        "{err}"
    );

    let runaway = "struct Box<T> { val T }\nfn grow<T>(x T) i64 { grow(Box<T> { val: x }) }\nfn main() i64 { grow(0) }";
    let err = analyze(runaway).err().unwrap();
    assert!(
        err.message
            .contains("generic instantiation limit exceeded for grow"),
        "{err}"
    );
}
