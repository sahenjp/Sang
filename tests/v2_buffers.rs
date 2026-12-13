use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Source(PathBuf);

impl Source {
    fn new(source: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "sang-v2-buffers-test-{}-{}.sg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }

    fn cli(&self, args: &[&str]) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_sangc"));
        command.arg("v2");
        for arg in args {
            if *arg == "FILE" {
                command.arg(&self.0);
            } else {
                command.arg(arg);
            }
        }
        command.output().unwrap()
    }

    fn run(&self, program_args: &[&str]) -> Output {
        let mut args = vec!["run", "FILE"];
        if !program_args.is_empty() {
            args.push("--");
            args.extend_from_slice(program_args);
        }
        self.cli(&args)
    }

    fn build(&self) -> Binary {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let output = std::env::temp_dir().join(format!(
            "sang-v2-built-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let out = self.cli(&["build", "FILE", "-o", output.to_str().unwrap()]);
        assert!(
            out.status.success(),
            "build failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Binary(output)
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct Binary(PathBuf);

impl Binary {
    fn run(&self, args: &[&str]) -> Output {
        let mut command = Command::new(&self.0);
        command.args(args);
        command.output().unwrap()
    }
}

impl Drop for Binary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn assert_success(out: &Output) {
    assert!(out.status.success(), "{}", stderr(out));
}

const CONTRACT: &str = r#"fn main() i64 {
  let n = 1000;
  mut a = buffer(n, 0);
  mut s = 0;
  for i in 0..n {
    a[i] = i % 17;
  }
  for i in 0..n {
    s = s + a[i];
  }
  s
}
"#;

#[test]
fn shared_buffer_contract_agrees_between_jit_and_aot() {
    let src = Source::new(CONTRACT);
    let jit = src.run(&[]);
    assert_success(&jit);
    assert_eq!(stdout(&jit), "7979\n");

    let binary = src.build();
    let aot = binary.run(&[]);
    assert_success(&aot);
    assert_eq!(stdout(&aot), "7979\n");
}

#[test]
fn dynamic_args_and_read_only_slice_parameters_work_in_both_backends() {
    let src = Source::new(include_str!("../examples/v2/dot_product.sg"));
    let jit = src.run(&["1000"]);
    assert_success(&jit);
    assert_eq!(stdout(&jit), "87347\n");

    let binary = src.build();
    let aot = binary.run(&["1000"]);
    assert_success(&aot);
    assert_eq!(stdout(&aot), "87347\n");
}

#[test]
fn zero_trip_and_descending_ranges_do_not_execute_or_rewind() {
    let src = Source::new(
        "fn main() i64 {\n  mut s = 7;\n  for i in 5..5 { s = 0; }\n  for i in 3..-2 { s = 0; }\n  s\n}\n",
    );
    for out in [src.run(&[]), src.build().run(&[])] {
        assert_success(&out);
        assert_eq!(stdout(&out), "7\n");
    }
}

#[test]
fn scalar_wrapping_mutation_and_recursion_agree_between_backends() {
    let src = Source::new(
        "fn fib(n i64) i64 {\n  if n < 2 { n } else { fib(n - 1) + fib(n - 2) }\n}\nfn main() i64 {\n  mut x = 9223372036854775807;\n  x = x + 1;\n  fib(10) + x - 55\n}\n",
    );
    let jit = src.run(&[]);
    assert_success(&jit);
    let aot = src.build().run(&[]);
    assert_success(&aot);
    assert_eq!(stdout(&jit), "-9223372036854775808\n");
    assert_eq!(stdout(&aot), stdout(&jit));
}

#[test]
fn expression_statements_and_unit_if_control_flow_work_in_both_backends() {
    let src = Source::new(
        "fn main() i64 {\n  mut x = 0;\n  if 1 < 2 { x = 1; } else { x = 2; }\n  x + 1;\n  for i in 0..5 {\n    if i % 2 == 0 { x = x + 1; } else { x = x + 2; }\n  }\n  x\n}\n",
    );
    for out in [src.run(&[]), src.build().run(&[])] {
        assert_success(&out);
        assert_eq!(stdout(&out), "8\n");
    }
}

#[test]
fn invalid_buffer_sizes_and_indexes_are_runtime_diagnostics() {
    for (source, message) in [
        (
            "fn main() i64 { mut a = buffer(-1, 0); 0 }\n",
            "invalid buffer size",
        ),
        (
            "fn main() i64 { mut a = buffer(2, 0); a[2] = 1; 0 }\n",
            "index out of bounds",
        ),
        (
            "fn main() i64 { mut a = buffer(2, 0); a[-1] = 1; 0 }\n",
            "index out of bounds",
        ),
        (
            "fn main() i64 { mut a = buffer(0, 0); a[0] }\n",
            "index out of bounds",
        ),
    ] {
        let src = Source::new(source);
        for out in [src.run(&[]), src.build().run(&[])] {
            assert_eq!(out.status.code(), Some(1));
            assert!(out.stdout.is_empty());
            assert!(stderr(&out).contains(message), "{}", stderr(&out));
            assert!(!stderr(&out).contains("panicked"), "{}", stderr(&out));
        }
    }
}

#[test]
fn malformed_missing_and_out_of_range_program_args_are_checked() {
    let source = "fn main() i64 { arg(0) }\n";
    let src = Source::new(source);
    let binary = src.build();

    let ok = binary.run(&["-42"]);
    assert_success(&ok);
    assert_eq!(stdout(&ok), "-42\n");

    for (args, message) in [
        (&[][..], "missing integer argument 0"),
        (&["nope"][..], "invalid integer argument 0"),
        (&["9223372036854775808"][..], "invalid integer argument 0"),
        (&["1x"][..], "invalid integer argument 0"),
    ] {
        let out = binary.run(args);
        assert_eq!(out.status.code(), Some(1));
        assert!(stderr(&out).contains(message), "{}", stderr(&out));
    }

    let negative_index = Source::new("fn main() i64 { arg(-1) }\n");
    let out = negative_index.run(&["1"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        stderr(&out).contains("invalid argument index"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn type_errors_cover_immutability_buffer_ownership_slices_and_name_collisions() {
    for (source, message) in [
        (
            "fn main() i64 { let x = 1; x = 2; x }\n",
            "cannot assign immutable",
        ),
        (
            "fn main() i64 { mut a = buffer(1, 0); let b = a; 0 }\n",
            "cannot copy or move buffer",
        ),
        (
            "fn main() i64 { mut a = buffer(1, 0); a = buffer(1, 0); 0 }\n",
            "cannot replace buffer",
        ),
        (
            "fn read(a [i64]) i64 { a[0] = 1; 0 }\nfn main() i64 { 0 }\n",
            "indexed assignment expects an owned",
        ),
        (
            "fn len() i64 { 0 }\nfn main() i64 { 0 }\n",
            "collides with a builtin",
        ),
        (
            "fn main() i64 { let len = 1; len }\n",
            "collides with a builtin",
        ),
        (
            "fn main() i64 { let i = 0; for i in 0..1 { 0; } i }\n",
            "duplicate binding i",
        ),
        (
            "fn main() i64 { for i in 0..1 { i = 1; } 0 }\n",
            "cannot assign immutable",
        ),
        (
            "fn main() i64 { let a = buffer(1, 0); a[0] = 1; 0 }\n",
            "immutable buffer",
        ),
    ] {
        let src = Source::new(source);
        let out = src.cli(&["check", "FILE"]);
        assert!(!out.status.success(), "unexpected success: {source}");
        assert!(stderr(&out).contains(message), "{source}: {}", stderr(&out));
        assert!(!stderr(&out).contains("panicked"), "{}", stderr(&out));
    }
}

#[test]
fn build_rejects_output_that_would_overwrite_source() {
    let src = Source::new("fn main() i64 { 1 }\n");
    let before = fs::read_to_string(&src.0).unwrap();
    let path = src.0.to_str().unwrap().to_owned();
    let out = src.cli(&["build", "FILE", "-o", path.as_str()]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("overwrite source"),
        "{}",
        stderr(&out)
    );
    assert_eq!(fs::read_to_string(&src.0).unwrap(), before);
}

#[test]
fn fmt_inspect_and_patch_remain_coherent_for_imperative_programs() {
    let src = Source::new(CONTRACT);
    let formatted = src.cli(&["fmt", "FILE"]);
    assert_success(&formatted);
    let formatted = stdout(&formatted);
    assert!(formatted.contains("mut a = buffer(n, 0);"), "{formatted}");
    assert!(formatted.contains("for i in 0..n {"), "{formatted}");

    let reparsed = Source::new(&formatted);
    assert_success(&reparsed.cli(&["check", "FILE"]));
    let formatted_again = reparsed.cli(&["fmt", "FILE"]);
    assert_success(&formatted_again);
    assert_eq!(stdout(&formatted_again), formatted);

    let inspect = reparsed.cli(&["inspect", "FILE"]);
    assert_success(&inspect);
    let inspect = stdout(&inspect);
    assert!(inspect.contains("expr main:for0.end"), "{inspect}");
    assert!(
        inspect.contains("expr main:for1.body.assign0.r type=i64 kind=index"),
        "{inspect}"
    );
    let revision = inspect
        .lines()
        .find_map(|line| line.strip_prefix("revision: "))
        .unwrap();

    let patch = reparsed.cli(&["patch", "FILE", "main:for0.end", revision, "n"]);
    assert_success(&patch);
    let preview = stdout(&patch);
    assert_success(&Source::new(&preview).cli(&["check", "FILE"]));
}
