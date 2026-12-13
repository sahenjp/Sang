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
        "fn main():\n  let a = [1]\n  let b = a",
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
    assert_eq!(out.stdout, b"sangc 0.1.0\n")
}
