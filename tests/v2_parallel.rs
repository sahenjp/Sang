use sangc::v2::{cli::analyze, format};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

struct Programs(PathBuf);

fn run(command: &mut Command) -> Output {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("parallel program timed out: {command:?}");
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    child.wait_with_output().unwrap()
}

impl Programs {
    fn new(source: &str) -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "sang-par-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let this = Self(dir);
        let parsed = analyze(source).unwrap().parsed;
        let formatted = format::format(&parsed);
        assert_eq!(
            format::format(&analyze(&formatted).unwrap().parsed),
            formatted
        );
        fs::write(this.0.join("main.sg"), formatted).unwrap();
        for (name, flags) in [
            ("app", &[][..]),
            ("native", &["--native"][..]),
            ("debug", &["-g"][..]),
            ("app.exe", &[][..]),
        ] {
            let build = run(Command::new(env!("CARGO_BIN_EXE_sangc"))
                .current_dir(&this.0)
                .args(["v2", "build", "main.sg"])
                .args(flags)
                .args(["-o", name]));
            assert!(
                build.status.success(),
                "{}",
                String::from_utf8_lossy(&build.stderr)
            );
        }
        this
    }
    fn check(&self, args: &[i64], stdout: &str, error: Option<&str>) {
        let args = args.iter().map(i64::to_string).collect::<Vec<_>>();
        let mut jit = Command::new(env!("CARGO_BIN_EXE_sangc"));
        jit.current_dir(&self.0)
            .args(["v2", "run", "main.sg", "--"]);
        for mut cmd in [
            jit,
            Command::new(self.0.join("app")),
            Command::new(self.0.join("native")),
            Command::new(self.0.join("debug")),
        ] {
            let out = run(cmd.args(&args));
            let err = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(i32::from(error.is_some())),
                "{cmd:?}: {err}"
            );
            assert_eq!(out.stdout, stdout.as_bytes(), "{cmd:?}: {err}");
            let want = error
                .map(|message| format!("sang runtime error: {message}\n"))
                .unwrap_or_default();
            assert_eq!(err, want, "{cmd:?}");
        }
    }
}
impl Drop for Programs {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn ranges_use_wrapping_add_and_signed_half_open_bounds() {
    let p = Programs::new(
        "fn map(x i64) i64 { x * x - x + 9223372036854775807 }
        fn main() i64 { par_sum(arg(0), arg(1), arg(2), map) }",
    );
    for (lo, hi, workers) in [
        (-30, 57, 7),
        (1, 3, 64),
        (-41, -40, 1),
        (0, 0, 2),
        (5, -9, 3),
        (i64::MIN, i64::MIN + 11, 5),
        (i64::MAX - 7, i64::MAX, 3),
        (0, 10007, 4),
    ] {
        let expected = (lo..hi).fold(0i64, |sum, i| {
            sum.wrapping_add(i.wrapping_mul(i).wrapping_sub(i).wrapping_add(i64::MAX))
        });
        p.check(&[lo, hi, workers], &format!("{expected}\n"), None);
    }
    for invalid in [i64::MIN, -1, 0, 65, i64::MAX] {
        p.check(
            &[0, 0, invalid],
            "",
            Some("parallel worker count must be in 1..=64"),
        );
    }
}

#[test]
fn borrowed_inputs_remain_live_and_are_reused_after_each_join() {
    let p = Programs::new(
        "fn eval(xs [i64], workers i64) i64 {
            par_sum_by(xs, workers, |v i64| v * v)
        }
        fn main() i64 {
            let n = arg(0)
            let workers = arg(1)
            mut xs = buffer(n, -3)
            mut total = 0
            for pass in 0..8 {
                total += eval(xs, workers)
                for i in 0..n { xs[i] = i - pass }
            }
            total + par_sum_by(xs, workers, |v i64| v)
        }",
    );
    for (n, workers) in [(0, 4), (1, 2), (35, 6), (999, 1), (65537, 4)] {
        let mut total = n * 9;
        for pass in 0..7 {
            total += (0..n).map(|i| (i - pass) * (i - pass)).sum::<i64>();
        }
        total += (0..n).map(|i| i - 7).sum::<i64>();
        p.check(&[n, workers], &format!("{total}\n"), None);
    }
}

#[test]
fn reductions_before_fused_producers_keep_their_worker_signatures() {
    let p = Programs::new(
        "fn sum(x [i64]) i64 {
            mut total = 0
            for i in 0..len(x) { total += x[i] }
            total
        }
        fn main() i64 {
            let values = buffer(3, 2)
            let n = par_sum(0, 4, 2, |x i64| x) + par_sum_by(values, 2, |x i64| x)
            mut data = buffer(n, 0)
            for i in 0..n { data[i] = i * 2 }
            sum(data)
        }",
    );
    p.check(&[], "132\n", None);
}

#[test]
fn numeric_helpers_do_not_touch_string_regions_of_the_calling_application() {
    let p = Programs::new(
        r#"fn add(x i64) i64 { x + 1 }
        fn cost(x i64) i64 {
            mut value = x
            for i in 0..4 { value = add(value) }
            value
        }
        fn main() i64 !io {
            mut text = "answer"
            for i in 0..3 {
                let v = par_sum(0, 103, 5, cost)
                text = str_concat(text, int_to_str(v))
            }
            println(text)
        }"#,
    );
    p.check(&[], "answer566556655665\n", None);
}

#[test]
fn failing_workers_report_one_diagnostic_and_preserve_earlier_output() {
    for (body, error) in [
        ("10 / (x - 97)", "division by zero"),
        ("x % 0", "division by zero"),
        ("-9223372036854775808 / -1", "integer division overflow"),
        ("fail(x)", "maximum call depth exceeded"),
    ] {
        let p = Programs::new(&format!(
            "fn fail(x i64) i64 {{ {body} }}
            fn main() i64 {{ write_byte(65); par_sum(0, 100, 6, fail) }}"
        ));
        p.check(&[], "A", Some(error));
    }
    let empty = Programs::new("fn main() i64 { par_sum(9, 3, 2, |i i64| i / 0) }");
    empty.check(&[], "0\n", None);
}

#[test]
fn parallel_callbacks_cannot_hide_shared_state_or_an_unknown_target() {
    for (helper, why) in [
        ("write_byte(x)", "write_byte"),
        ("read_byte()", "read_byte"),
        ("arg(0)", "arg"),
        ("if false { write_byte(x) } else { x }", "write_byte"),
        ("str_len(int_to_str(x))", "int_to_str"),
        ("par_sum(0, x, 2, |n i64| n)", "parallel callback"),
        ("labs(x)", "labs"),
        ("let f = |v i64| v; f(x)", "parallel callback"),
        ("let data = buffer(x, 2); len(data)", "nonnumeric"),
    ] {
        let source = format!(
            r#"extern "C" fn labs(n i64) i64
            fn inner(x i64) i64 {{ {helper} }}
            fn outer(x i64) i64 {{ inner(x) + 3 }}
            fn main() i64 {{ par_sum(1, 22, 3, outer) }}"#
        );
        let err = analyze(&source).err().expect("compile-time rejection");
        assert!(
            err.message.contains(why) && err.message.contains("parallel callback"),
            "{source}: {err}"
        );
        assert!(err.span.is_some());
    }
    for expression in [
        "par_sum(0, 1, 2, |x i64| x == 1)",
        "par_sum(0, 1, 2, |x bool| 1)",
        "par_sum(0, 1, 2, 7)",
        "par_sum(0, 1, 2)",
        "par_sum_by(123, 2, |i i64| i)",
        "let f = |x i64| x; par_sum(0, 1, 2, f)",
        "let y = 2; par_sum(0, 1, 2, |x i64| x + y)",
    ] {
        assert!(
            analyze(&format!("fn main() i64 {{ {expression} }}")).is_err(),
            "{expression}"
        );
    }
}

#[test]
fn masked_lanes_widen_before_summing_and_keep_scalar_tails() {
    let p = Programs::new(
        "fn step(x i64) i64 {
            mut v = x
            for i in 0..5 {
                v = bit_and(bit_xor(v * 1664525 + 1013904223, v / 128), 4294967295)
            }
            v
        }
        fn main() i64 { par_sum(arg(0), arg(1), arg(2), step) }",
    );
    for (lo, n, workers) in [
        (-59, 109, 5),
        (0, 1, 1),
        (0, 3, 1),
        (0, 4, 1),
        (0, 5, 1),
        (3, 26, 3),
        (0, 1010, 4),
        ((1 << 32) - 40, 40, 3),
        ((1 << 32) - 11, 64, 4),
        (1 << 33, 17, 1),
        (i64::MIN, 129, 7),
        (i64::MAX - 40, 40, 3),
    ] {
        let hi = lo + n;
        let expected: i64 = (lo..hi)
            .map(|mut v| {
                for _ in 0..5 {
                    v = (v.wrapping_mul(1664525).wrapping_add(1013904223) ^ (v / 128))
                        & 0xffff_ffff;
                }
                v
            })
            .sum();
        p.check(&[lo, hi, workers], &format!("{expected}\n"), None);
    }
}

#[test]
fn full_width_lanes_preserve_negative_products_and_unaligned_slice_partitions() {
    let p = Programs::new(
        "fn map(x i64) i64 { bit_or(x * x, 4611686018427387904) - x }
         fn main() i64 {
             let n = arg(0)
             let start = arg(1)
             let workers = arg(2)
             mut a = buffer(n, 0)
             for i in 0..n { a[i] = start + i }
             par_sum_by(a, workers, map) + 3 * par_sum(start, start + n, workers, map)
         }",
    );
    for (start, n, workers) in [
        (-3, 0, 1),
        (11, 3, 1),
        (i64::MIN, 21, 3),
        (i64::MAX - 63, 63, 7),
        (-170, 1003, 5),
        (10000000000, 8199, 8),
    ] {
        let sum = (start..start + n).fold(0i64, |s, x| {
            s.wrapping_add((x.wrapping_mul(x) | (1 << 62)).wrapping_sub(x))
        });
        p.check(
            &[n, start, workers],
            &format!("{}\n", sum.wrapping_mul(4)),
            None,
        );
    }
}

#[test]
fn unproven_or_trapping_divides_never_use_unsigned_lane_shifts() {
    let p = Programs::new(
        "fn map(x i64) i64 { bit_and((x - 150) / 4, 255) }
         fn main() i64 { par_sum(0, 427, 3, map) }",
    );
    let total: i64 = (0..427).map(|x| ((x - 150) / 4) & 255).sum();
    p.check(&[], &format!("{total}\n"), None);
    let trap = Programs::new("fn main() i64 { par_sum(0, 257, 1, |x i64| 2 / (x - 6)) }");
    trap.check(&[], "", Some("division by zero"));
}

#[test]
fn par_sum_with_reads_shared_slice_and_uses_local_buffers_safely() {
    let p = Programs::new(
        "fn work(i i64, ctx [i64]) i64 {
            mut tmp = buffer(4, 0)
            for k in 0..4 { tmp[k] = ctx[i] + k }
            tmp[0] + tmp[1] + tmp[2] + tmp[3]
         }
         fn main() i64 {
            let n = arg(0)
            let workers = arg(1)
            mut ctx = buffer(n, 0)
            for i in 0..n { ctx[i] = i * 3 + 1 }
            par_sum_with(ctx, 0, n, workers, work)
         }",
    );
    for (n, workers) in [(0, 4), (1, 2), (17, 4), (129, 8)] {
        let expected: i64 = (0..n).map(|i| 4 * (i * 3 + 1) + 6).sum();
        p.check(&[n, workers], &format!("{expected}\n"), None);
    }
    p.check(&[10, 0], "", Some("parallel worker count must be in 1..=64"));
    p.check(&[10, 65], "", Some("parallel worker count must be in 1..=64"));
}

#[test]
fn par_sum_with_rejects_forbidden_operations() {
    for bad in [
        // Write to borrowed slice
        "fn w(i i64, ctx [i64]) i64 { ctx[i] = 1; 0 }
         fn main() i64 { mut b = buffer(4, 0); par_sum_with(b, 0, 4, 2, w) }",
        // Indirect IO via helper
        "fn io_helper(x i64) i64 !io { println(\"hi\"); x }
         fn w(i i64, ctx [i64]) i64 !io { io_helper(ctx[i]) }
         fn main() i64 !io { mut b = buffer(4, 0); par_sum_with(b, 0, 4, 2, w) }",
        // Forbidden arg() inside callback
        "fn w(i i64, ctx [i64]) i64 { arg(0) + ctx[i] }
         fn main() i64 { mut b = buffer(4, 0); par_sum_with(b, 0, 4, 2, w) }",
        // Nested par_sum_with
        "fn inner(i i64, ctx [i64]) i64 { ctx[i] }
         fn outer(i i64, ctx [i64]) i64 { par_sum_with(ctx, 0, 2, 2, inner) + i }
         fn main() i64 { mut b = buffer(4, 0); par_sum_with(b, 0, 4, 2, outer) }",
    ] {
        assert!(analyze(bad).is_err(), "expected rejection for:\n{bad}");
    }
}

#[test]
fn string_root_table_stays_consistent_across_repeated_worker_joins() {
    let p = Programs::new(
        r#"fn main() i64 !io {
            mut text = "s"
            for i in 0..40 {
                let v = par_sum(0, 500, 8, |x i64| x * 3 + 1) + i - i
                text = str_concat(text, int_to_str(v))
                if str_len(text) > 24 { text = str_slice(text, 0, 24) }
            }
            println(text)
            0
        }"#,
    );
    let mut expected = String::from("s");
    for _ in 0..40 {
        let v: i64 = (0..500).map(|x| x * 3 + 1).sum();
        expected.push_str(&v.to_string());
        if expected.len() > 24 {
            expected.truncate(24);
        }
    }
    p.check(&[], &format!("{expected}\n"), None);
}
