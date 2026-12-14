use sangc::v2::{cli::analyze, format, mir::MirInst};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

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
    let dir = Scratch(std::env::temp_dir().join(format!(
        "sang-fn-values-{}-{}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir(&dir.0).unwrap();
    fs::write(dir.0.join("main.sg"), source).unwrap();
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .current_dir(&dir.0)
            .arg("v2")
            .args(args)
            .output()
            .unwrap()
    };
    assert_eq!(success(cli(&["run", "main.sg"])), expected);
    success(cli(&["build", "main.sg", "-o", "program"]));
    assert_eq!(
        success(Command::new(dir.0.join("program")).output().unwrap()),
        expected
    );
}

#[test]
fn higher_order_example_keeps_function_addresses_and_indirect_calls() {
    let source = include_str!("../examples/v2/higher_order.sg");
    let analysis = analyze(source).unwrap();
    let mut insts = analysis
        .mir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions);
    assert!(insts
        .clone()
        .any(|i| matches!(i, MirInst::FuncAddr { function, .. } if function == "inc")));
    assert!(insts.any(|i| matches!(i, MirInst::CallIndirect { .. })));
    both(source, "42\n");
}

#[test]
fn named_functions_and_inline_lambdas_are_interchangeable() {
    both(
        r#"
fn add(x, y i64) i64 { x + y }
fn inc(x i64) i64 { x + 1 }
fn apply(f fn(i64) i64, x i64) i64 { f(x) }
fn main() i64 {
    let f = add
    let a = apply(inc, 9)
    let b = apply(|x i64| inc(x), 10)
    let c = apply(fn(x i64) i64 { let y = x * 2; y }, 10)
    f(a, b) + c + (|| 1)()
}"#,
        "42\n",
    );
}

#[test]
fn returned_functions_fields_and_mutable_bindings_use_the_selected_pointer() {
    both(
        r#"
struct Ops { step fn(i64) i64 }
fn step(ops Ops, x i64) i64 { 0 }
fn choose(flag bool) fn(i64) i64 {
    if flag { |x i64| x + 1 } else { |x i64| x - 1 }
}
fn main() i64 {
    mut ops = Ops { step: choose(false) }
    let x = ops.step(41)
    ops.step = choose(true)
    mut f = choose(false)
    f = ops.step
    choose(true)(f(x))
}"#,
        "42\n",
    );
}

#[test]
fn generic_inference_handles_function_parameters_results_and_explicit_types() {
    both(
        r#"
fn id<T>(x T) T { x }
fn map<A, B>(f fn(A) B, x A) B { f(x) }
fn identity<T>() fn(T) T { |x T| x }
fn main() i64 {
    let f = id<fn(i64) i64>(|x i64| x + 1)
    let g = id(f)
    let ok = map(|n i64| n > 0, 1)
    if ok { identity<i64>()(g(41)) } else { 0 }
}"#,
        "42\n",
    );
}

#[test]
fn indirect_abi_preserves_slices_aggregate_results_and_scalar_widths() {
    both(
        r#"
struct Pair { value f64, flag bool }
fn pair(a [i64], x f64, ok bool) Pair { Pair { value: (a[0] as f64) + x, flag: ok } }
fn main() i64 {
    let data = buffer(1, 20)
    let make fn([i64], f64, bool) Pair = pair
    let p = make(data, 2.5, true)
    let read = fn(p Pair) f64 { p.value }
    if p.flag { (read(p) as i64) + data[0] } else { 0 }
}"#,
        "42\n",
    );
}

#[test]
fn formatter_round_trips_nested_function_types_and_lambda_bodies() {
    let source = "fn id<T>(x T) T {x}
fn main() i64 {
    let apply = |f fn(i64) i64, x i64| f(x)
    let g = id<fn(i64) i64>(fn(x i64) i64 { let y=x+1
    y })
    apply(g,41)
}";
    let analysis = analyze(source).unwrap();
    assert_eq!(analysis.parsed.cst.source_text(), source);
    let formatted = format::format(&analysis.parsed);
    assert!(
        formatted.contains("|f fn(i64) i64, x i64| f(x)"),
        "{formatted}"
    );
    assert!(
        formatted.contains("id<fn(i64) i64>(fn(x i64) i64 {"),
        "{formatted}"
    );
    assert!(formatted.contains("let y = x + 1;"), "{formatted}");
    assert_eq!(
        format::format(&analyze(&formatted).unwrap().parsed),
        formatted
    );
}

#[test]
fn type_and_capture_errors_have_source_spans() {
    for (body, message) in [
        (
            "let x = 1; let f = |y i64| x + y; f(41)",
            "cannot capture outer local x",
        ),
        (
            "let inc = |x i64| x; let f = fn() i64 { inc(1) }; f()",
            "cannot capture outer local inc",
        ),
        (
            "mut x = 1; let f = fn() i64 { x = 2; 0 }; f()",
            "cannot capture outer local x",
        ),
        (
            "let f fn(bool) i64 = inc; 0",
            "expects fn(bool) i64, got fn(i64) i64",
        ),
        ("let f = inc; f(true)", "f argument 1 expects i64, got bool"),
        ("let f = inc; f()", "f expects 1 arguments, got 0"),
        ("let f = 42; f(1)", "not callable"),
        (
            "let f = fn(x i64) bool { x }; 0",
            "lambda returns bool, got i64",
        ),
        ("let f = |x [i64]| x; 0", "lambda cannot return [i64]"),
        ("let f = |x i64| unknown; 0", "unknown variable unknown"),
    ] {
        let source = format!("fn inc(x i64) i64 {{ x + 1 }} fn main() i64 {{ {body} }}");
        let error = analyze(&source).err().expect(body);
        assert!(error.message.contains(message), "{body}: {error}");
        assert!(error.span.is_some_and(|span| !source[span].is_empty()));
    }
}

#[test]
fn byte_output_reachability_requires_an_indirect_call() {
    both(
        "fn main() i64 { let unused = |x i64| write_byte(x); 42 }",
        "42\n",
    );
    both(
        "fn emit(x i64) i64 { write_byte(x) }
          fn invoke(f fn(i64) i64) i64 { f(65) }
          fn main() i64 { invoke(emit) }",
        "A",
    );
}

#[test]
fn function_values_cannot_erase_effects_or_extern_calling_conventions() {
    for (declaration, reason) in [
        ("fn f() i64 !io { 42 }", "declared effects"),
        (r#"extern "C" fn f() i32"#, "C ABI"),
    ] {
        let source = format!("{declaration}\nfn main() i64 {{ let ptr = f; ptr() }}");
        let error = analyze(&source).err().expect("invalid function value");
        assert!(error.message.contains(reason), "{error}");
    }
}
