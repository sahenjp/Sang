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
            "sang-cli-{}-{}.sg",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, source).unwrap();
        Self(path)
    }
    fn patch(&self, name: &str, code: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .arg("patch")
            .arg(&self.0)
            .args(["--fn", name, "--code", code])
            .output()
            .unwrap()
    }
    fn read(&self) -> String {
        fs::read_to_string(&self.0).unwrap()
    }
    fn json(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_sangc"))
            .args(["check", "--json"])
            .arg(&self.0)
            .output()
            .unwrap()
    }
}
impl Drop for Source {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn patch_replaces_only_one_function() {
    let before = "# fn f()\r\nfn foo():\r\n  let a = 1\r\n\r\n";
    let after = "\r\n\r\n# keep 音\r\nfn main():\r\n  println(f(1))";
    let src = Source::new(&format!("{before}fn f(x i64) -> i64:\r\n  return x{after}"));
    for code in [
        "fn f(x i64) -> i64:\n  return x * 2",
        "fn f(x i64) -> i64:\n  return x * 3",
        "fn f<T>(x T) -> T:\n  return x",
    ] {
        let out = src.patch("f", code);
        assert!(
            out.status.success(),
            "{:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            src.read(),
            format!("{before}{}{after}", code.replace('\n', "\r\n"))
        );
    }
    assert!(src
        .patch("main", "fn main():\n  println(2)\n")
        .status
        .success());
    assert!(src.read().ends_with("fn main():\r\n  println(2)"));
}

#[test]
fn failed_patch_keeps_source() {
    let original = "fn main():\n  println(1)\n";
    let src = Source::new(original);
    for (name, code) in [
        ("other", "fn other():\n  let x = 2"),
        ("main", "fn renamed():\n  let x = 2"),
        ("main", "fn main():\n  println(unknown)"),
        (
            "main",
            "fn main():\n  println(2)\nfn injected():\n  let x = 2",
        ),
        ("main", "fn main():"),
    ] {
        assert!(!src.patch(name, code).status.success());
        assert_eq!(src.read(), original);
    }
}

#[test]
fn json_diagnostics_and_exit_codes() {
    let src = Source::new("fn main():\n  println(1)");
    let ok = src.json();
    assert!(ok.status.success());
    assert_eq!(ok.stdout, b"{\"ok\":true,\"diagnostics\":[]}\n");
    fs::write(&src.0, "fn main():\n  if true:\n    println(x)").unwrap();
    let out = src.json();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stderr.is_empty());
    assert_eq!(String::from_utf8(out.stdout).unwrap(),format!("{{\"ok\":false,\"diagnostics\":[{{\"severity\":\"error\",\"file\":{:?},\"line\":3,\"message\":\"unknown variable x\"}}]}}\n",src.0));
    fs::write(&src.0, "fn main():\n  let \"bad\" = 1").unwrap();
    assert!(String::from_utf8(src.json().stdout)
        .unwrap()
        .contains(r#"invalid name \"bad\""#));
    fs::remove_file(&src.0).unwrap();
    let out = src.json();
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stdout)
        .unwrap()
        .contains("\"line\":null"));
}

#[test]
fn float_reduction_fast_math_is_explicit() {
    let src=Source::new("fn main():\n  let a = [1.25, 0.25]\n  mut sum = 0.0\n  for i in 0..len(a):\n    sum = sum + a[i]\n  println(sum)");
    let out = Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("run")
        .arg(&src.0)
        .arg("--fast-math")
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout, b"1.5\n");
}
