use sangc::{
    ast::{Kind, Stmt},
    check,
    lexer::lex,
    parser::parse,
};
use std::{
    fs,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

fn run(src: &str) -> Output {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "sang-test-{}-{}.sg",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&path, src).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("run")
        .arg(&path)
        .output()
        .unwrap();
    fs::remove_file(path).unwrap();
    output
}
fn expect(src: &str, want: &str) {
    let out = run(src);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, want.as_bytes())
}
#[test]
fn lex_ranges_strings_comments() {
    let lines = lex("# skip\n  0..3 |> f(\"# 音\") # x").unwrap();
    assert_eq!(
        lines[0].tokens,
        ["0", "..", "3", "|>", "f", "(", "\"# 音\"", ")"]
    );
    assert_eq!(lines[0].indent, 2);
    for bad in ["\tfoo", "\"oops", "😀", ";"] {
        assert!(lex(bad).is_err())
    }
}
#[test]
fn pipeline_inserts_first_argument() {
    let p = parse(lex("fn main():\n    1 + 2 |> f |> g(3)").unwrap()).unwrap();
    let Stmt::Eval(x) = &p[0].body[0].1 else {
        panic!()
    };
    let Kind::Call(g, a) = &x.kind else { panic!() };
    assert_eq!(g, "g");
    assert_eq!(a.len(), 2);
    assert!(matches!(&a[0].kind,Kind::Call(f,_) if f=="f"));
}
#[test]
fn reject_invalid_programs() {
    for src in [
        "fn main():\n  let x = 1\n  x = 2",
        "fn main():\n  println(1 + 2.0)",
        "fn main():\n  while 1:\n    println(1)",
        "fn main():\n  let a = [1]\n  a[0] = 3",
        "fn main():\n  let a = [1]\n  let b = a\n  println(a[0])",
        "fn main():\n  println(1)\n   println(2)",
        "fn main():\n  1 |> unknown",
        "fn f():\n  println(1)\nfn main():\n  f()",
        "fn f() !io:\n  println(1)\nfn g():\n  f()\nfn main():\n  g()",
        "fn f(a bool) -> i64:\n  if a:\n    return 1\nfn main():\n  println(f(false))",
        "fn main():\n  let a = [1, true]",
        "fn main():\n  let x = false\n  println(x[0])",
    ] {
        assert!(check(src).is_err(), "{src}")
    }
}
#[test]
fn native_loops_and_pipeline() {
    expect(
        r#"fn twice(n i64) -> i64:
    return n * 2

fn add(x i64, y i64) -> i64:
    return x + y

fn main():
    mut a = buffer(3, 0)
    for i in 0..len(a):
        a[i] = i |> twice |> add(2)
    mut i = 0
    while i < len(a):
        println(a[i])
        i = i + 1
    let b = [0.25, 1.5]
    println(b[0] * b[1])
"#,
        "2\n4\n6\n0.375\n",
    )
}
#[test]
fn tagged_values_and_branches() {
    expect(
        r#"fn choose(b bool) -> Option<i64>:
    if b:
        return some(42)
    else:
        return none()

fn divide(x i64) -> Result<i64, str>:
    if x == 0:
        return err("zero")
    return ok(10 / x)

fn main():
    println(choose(true) |> unwrap_or(0))
    println(is_some(choose(false)))
    println(error_or(divide(0), "") == "zero")
    println(unwrap_or(divide(2), 0))
"#,
        "42\nfalse\ntrue\n5\n",
    )
}
#[test]
fn runtime_checks() {
    for (stmt, msg) in [
        ("println(a[-1])", "index out of bounds"),
        ("println(a[1])", "index out of bounds"),
        ("println(2 / 0)", "invalid division"),
        ("let b = buffer(-1, 1)", "invalid length"),
    ] {
        let out = run(&format!("fn main():\n  let a = [1]\n  {stmt}"));
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(msg))
    }
}
#[test]
fn hello() {
    expect(include_str!("../examples/hello.sg"), "Hello, Sang!\n")
}
#[test]
fn version() {
    let out = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("--version")
        .output()
        .unwrap();
    assert_eq!(out.stdout, b"sangc 2.0.0\n")
}

#[test]
fn generic_calls_specialize_once_per_type_and_recurse() {
    let src = r#"fn id<T>(x T) -> T:
    return x

fn repeat<T>(x T, n i64) -> T:
    if n == 0:
        return id(x)
    return repeat(x, n - 1)

fn first<T, U>(a [T], fallback U) -> T:
    return a[0]

fn main():
    let a = [1.25]
    println(id(42))
    17 |> repeat(3) |> println
    println(id(true))
    println(id("ok"))
    println(id(first(a, false)))
    println(unwrap_or(id(some(11)), 0))
"#;
    let functions = check(src).unwrap();
    assert_eq!(
        functions
            .iter()
            .filter(|f| f.name.ends_with("_id_Int"))
            .count(),
        1
    );
    assert!(functions.iter().all(|f| f.params.is_empty()));
    expect(src, "42\n17\ntrue\nok\n1.25\n11\n");
}

#[test]
fn generic_constraints_are_checked() {
    for src in [
        "fn f<T>(a T, b T) -> T:\n  return a\nfn main():\n  println(f(1, true))",
        "fn f<T>(a T) -> T:\n  return a + a\nfn main():\n  println(f(false))",
        "fn f<T>(a T) -> T:\n  return true\nfn main():\n  println(f(1))",
        "fn f<T,T>(a T) -> T:\n  return a\nfn main():\n  println(0)",
        "fn f<T>() -> T:\n  return 1\nfn main():\n  println(0)",
        "fn f<T>(a T) -> T:\n  return a\nfn main():\n  f(println(0))",
        "fn f<T>(a [T]) -> [T]:\n  return a\nfn main():\n  println(0)",
        "fn f<T>(a [T]) -> T:\n  return a[0]\nfn main():\n  println(f(1))",
    ] {
        assert!(check(src).is_err(), "{src}");
    }
}

#[test]
fn owner_moves_and_lexical_views() {
    expect(
        r#"fn pair(a [i64], b [i64]) -> i64:
    return a[0] + b[0]
fn main():
    mut a = buffer(4, 20)
    mut b = a
    if true:
        let view = borrow(b)
        let tail = slice(view, 1, len(view))
        println(pair(tail, b))
        println(len(tail))
    b[1] = 22
    let c = b
    let d = slice(c, 1, 2)
    println(pair(c, d))
    let empty = slice(c, 4, 4)
    println(len(empty))
    let x = [2.5]
    let y = x
    println(y[0])
"#,
        "40\n3\n42\n0\n2.5\n",
    );
}

#[test]
fn reject_invalid_moves_and_borrows() {
    for (body, reason) in [
        ("let b = a\n  println(a[0])", "use after move"),
        ("let b = a\n  a[0] = 2", "use after move"),
        (
            "if false:\n    let b = a\n  println(len(a))",
            "use after move",
        ),
        ("for i in 0..3:\n    let b = a", "cannot move"),
        ("while false:\n    let b = a", "cannot move"),
        ("let b = borrow(a)\n  let c = a", "borrowed"),
        ("let b = slice(a, 0, 1)\n  a[0] = 3", "borrowed"),
        ("let b = borrow(a)\n  b[0] = 2", "immutable"),
        ("let b = borrow(a)\n  mut c = b", "cannot move"),
        ("let b = slice(a, false, 1)", "expected Int"),
    ] {
        let src = format!("fn main():\n  mut a = buffer(2, 0)\n  {body}");
        let error = check(&src).unwrap_err();
        assert!(error.contains(reason), "{src}: {error}");
    }
    assert!(check("fn f(a [i64]):\n  mut b = a\nfn main():\n  println(0)").is_err());
}

#[test]
fn slice_checks_both_bounds() {
    for range in ["-1, 0", "1, 0", "0, 3"] {
        let out = run(&format!(
            "fn main():\n  let a = [1, 2]\n  let view = slice(a, {range})"
        ));
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains("slice out of bounds"));
    }
}

#[test]
fn loop_dependencies_and_memoization() {
    let src = r#"fn count(n i64) -> i64:
    if n < 2:
        return 1
    return count(n - 1) + count(n - 2)
fn main():
    mut a = buffer(5, 0)
    for i in 0..len(a):
        a[i] = i
    for i in 1..len(a):
        a[i] = a[i-1] + a[i]
    println(a[4])
    println(count(40))
    println(count(-1))
"#;
    let c = sangc::codegen::generate(&check(src).unwrap());
    assert_eq!(c.matches("#pragma GCC ivdep").count(), 1);
    expect(src, "10\n165580141\n1\n");
}
