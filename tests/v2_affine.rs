//! Differential coverage for the affine loop reduction pass in
//! `src/v2/mir/affine.rs`. Every transformed program is compared against an
//! independent wrapping-arithmetic oracle written here, against an
//! untransformable reference loop inside the same Sang program, and across
//! both backends; loops the pass must reject are checked to survive as loops
//! and to keep computing the same value.

use sangc::v2::{hir, jit, mir, syntax};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn compile(source: &str) -> mir::MirProgram {
    let parsed = syntax::parse(source).unwrap();
    let lowered = hir::lower(&parsed.program).unwrap();
    mir::build(&lowered).unwrap()
}

fn main_function<'a>(program: &'a mir::MirProgram) -> &'a mir::MirFunction {
    program
        .functions
        .iter()
        .find(|function| function.name == "main")
        .unwrap()
}

/// Back edges are the only cycles the language's structured control flow
/// produces, so counting them tells transformed from untouched loops.
fn back_edges(function: &mir::MirFunction) -> usize {
    function
        .blocks
        .iter()
        .enumerate()
        .filter(|(index, block)| {
            let Some(terminator) = &block.terminator else {
                return false;
            };
            match terminator {
                mir::Terminator::Jump { target, .. } => *target <= *index,
                mir::Terminator::Branch {
                    then_target,
                    else_target,
                    ..
                } => *then_target <= *index || *else_target <= *index,
                _ => false,
            }
        })
        .count()
}

/// The closed form computes the triangular factor with `n % 2`, which no
/// other part of these programs emits; it marks a rewrite that happened.
fn has_remainder(function: &mir::MirFunction) -> bool {
    function.blocks.iter().any(|block| {
        block.instructions.iter().any(|inst| {
            matches!(
                inst,
                mir::MirInst::Binary {
                    op: syntax::BinOp::Rem,
                    ..
                }
            )
        })
    })
}

fn affine_args(n: i64, a: i64, b: i64, s: i64) -> Vec<String> {
    vec![n.to_string(), a.to_string(), b.to_string(), s.to_string()]
}

/// The program under test: `acc = acc + a*i + b` over `0..n`, with every
/// operand taken from the command line so nothing folds at compile time.
const TEMPLATE: &str = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    let b = arg(2);
    let s = arg(3);
    mut acc = s;
    for i in 0..n { {body} }
    acc
}
";

fn program_with(body: &str) -> mir::MirProgram {
    compile(&TEMPLATE.replace("{body}", body))
}

/// Independent wrapping-arithmetic oracle: the loop spelled out in Rust.
fn reference(n: i64, a: i64, b: i64, seed: i64) -> i64 {
    let mut acc = seed;
    let mut i: i64 = 0;
    while i < n {
        acc = acc.wrapping_add(a.wrapping_mul(i).wrapping_add(b));
        i += 1;
    }
    acc
}

/// Independent oracle for trip counts too large to iterate: exact i128
/// arithmetic, truncated to the wrapping i64 the language uses.
fn closed_form(n: i64, a: i64, b: i64, seed: i64) -> i64 {
    let trips = n.max(0) as i128;
    let triangular = trips * (trips - 1) / 2 % (1i128 << 64);
    seed.wrapping_add(a.wrapping_mul(triangular as i64))
        .wrapping_add(b.wrapping_mul(trips as i64))
}

/// Pure helpers in a loop body: `opt` inlines them, splicing their blocks
/// between the call site and its continuation, so the body becomes a chain
/// of single-predecessor blocks whose jump args are SSA block params. Each
/// case pairs a main with the (slope, offset) its trips perform, spelled
/// for the wrapping oracle in `closed_form`.
#[test]
fn helper_call_chains_reduce_like_flat_bodies() {
    let helpers = "
fn inc(x i64) i64 { x + 1 }
fn twice(x i64) i64 { inc(inc(x)) }
fn mix(x, k i64) i64 { twice(x) * 3 + k }
fn poly(x i64) i64 { let a = x * 2; let b = a + 7; b * 3 - 1 }
fn add3(x, y, z i64) i64 { x + y + z }
";
    let cases: &[(&str, &dyn Fn(i64, i64) -> i64)] = &[
        // The dynamic bench's shape: mix(i + seed, seed) = (i + seed + 2)*3 + seed.
        (
            "fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n { total = total + mix(i + seed, seed) }
    total
}",
            &|n, seed| closed_form(n, 3, seed.wrapping_mul(4).wrapping_add(6), 0),
        ),
        // The index itself flows through a helper's block params.
        (
            "fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n { total = total + add3(i, seed, i) }
    total
}",
            &|n, seed| closed_form(n, 2, seed, 0),
        ),
        // A helper with internal lets: poly(x) = 6*x + 20.
        (
            "fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n { total = total + poly(i + seed) }
    total
}",
            &|n, seed| closed_form(n, 6, seed.wrapping_mul(6).wrapping_add(20), 0),
        ),
        // Two calls in one body splice two helper regions into one chain.
        (
            "fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n { total = total + inc(i) + twice(seed) }
    total
}",
            &|n, seed| closed_form(n, 1, seed.wrapping_add(3), 0),
        ),
    ];
    let inputs = [
        (0i64, 12345i64),
        (1, -7),
        (17, 99),
        (1000, -12345),
        (100000, 7),
        (i64::MAX, 12345),
    ];
    for (main, oracle) in cases {
        let program = compile(&format!("{helpers}{main}"));
        let function = main_function(&program);
        assert_eq!(back_edges(function), 0, "chain loop survived: {main}");
        assert!(has_remainder(function), "closed form missing: {main}");
        for (n, seed) in inputs {
            let result = jit::execute_with_args(&program, &[n.to_string(), seed.to_string()])
                .unwrap();
            let expected = oracle(n, seed);
            assert_eq!(result, expected, "main {main}: n {n}, seed {seed}");
        }
    }
}

/// Repeated squaring of an invariant must stop the match once the monomial
/// factor cap is crossed, while the largest legal power still reduces.
#[test]
fn repeated_squaring_is_bounded() {
    let preamble = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    mut total = 0;
    for i in 0..n {
";
    // a^8 has exactly the eight factors one monomial may carry.
    let bounded = format!(
        "{preamble}\
         let x1 = a * a;
        let x2 = x1 * x1;
        let x3 = x2 * x2;
        total = total + x3 * i
    }}
    total
}}
"
    );
    let program = compile(&bounded);
    assert_eq!(back_edges(main_function(&program)), 0, "a^8 must reduce");
    let a8 = |a: i64| {
        let mut value = a;
        for _ in 0..3 {
            value = value.wrapping_mul(value);
        }
        value
    };
    for (n, a) in [(0i64, 3i64), (10, -2), (i64::MAX, 5), (1 << 40, i64::MIN)] {
        let result = jit::execute_with_args(&program, &[n.to_string(), a.to_string()]).unwrap();
        assert_eq!(result, closed_form(n, a8(a), 0, 0), "n {n}, a {a}");
    }

    // One squaring more and the monomial would double past the cap, so the
    // loop must stay a loop and keep computing the right value.
    let unbounded = format!(
        "{preamble}\
         let x1 = a * a;
        let x2 = x1 * x1;
        let x3 = x2 * x2;
        let x4 = x3 * x3;
        total = total + x4 * i
    }}
    total
}}
"
    );
    let program = compile(&unbounded);
    assert!(
        back_edges(main_function(&program)) >= 1,
        "a^16 must survive as a loop"
    );
    let a16 = |a: i64| a8(a).wrapping_mul(a8(a));
    for (n, a) in [(0i64, 3i64), (7, -2), (100, 5)] {
        let result = jit::execute_with_args(&program, &[n.to_string(), a.to_string()]).unwrap();
        assert_eq!(result, closed_form(n, a16(a), 0, 0), "n {n}, a {a}");
    }
}

/// Chain shapes the pass must reject: a helper whose inlined body branches
/// or traps, a helper that stays a call, a second mutated local carried
/// across the chain. Each loop survives and keeps its value.
#[test]
fn unsupported_helper_chains_are_left_alone_and_stay_correct() {
    let cases: &[(&str, &dyn Fn(i64, i64) -> i64)] = &[
        // Inlined division leaves trap-check branches in the chain.
        (
            "fn half(x i64) i64 { x / 2 }
fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n { total = total + half(i + seed) }
    total
}",
            &|n, seed| {
                let mut acc = 0i64;
                let mut i = 0i64;
                while i < n {
                    acc = acc.wrapping_add(i.wrapping_add(seed).wrapping_div(2));
                    i += 1;
                }
                acc
            },
        ),
        // An inlined `if` puts a branch in the chain.
        (
            "fn pick(x i64) i64 { if x > 5 { x } else { 0 } }
fn main() i64 {
    let n = arg(0);
    mut total = 0;
    for i in 0..n { total = total + pick(i) }
    total
}",
            &|n, _seed| {
                let mut acc = 0i64;
                let mut i = 0i64;
                while i < n {
                    if i > 5 {
                        acc = acc.wrapping_add(i);
                    }
                    i += 1;
                }
                acc
            },
        ),
        // A recursive helper never inlines, so a call stays in the body.
        (
            "fn sumto(x i64) i64 { if x > 0 { x + sumto(x - 1) } else { 0 } }
fn main() i64 {
    let n = arg(0);
    mut total = 0;
    for i in 0..n { total = total + sumto(i) }
    total
}",
            &|n, _seed| {
                let mut acc = 0i64;
                let mut i = 0i64;
                while i < n {
                    let mut sum = 0i64;
                    let mut j = i;
                    while j > 0 {
                        sum = sum.wrapping_add(j);
                        j -= 1;
                    }
                    acc = acc.wrapping_add(sum);
                    i += 1;
                }
                acc
            },
        ),
        // A second mutable local written around the helper call.
        (
            "fn inc(x i64) i64 { x + 1 }
fn main() i64 {
    let n = arg(0);
    mut total = 0;
    mut tick = 0;
    for i in 0..n { total = total + inc(i); tick = tick + 1 }
    total - tick
}",
            &|n, _seed| {
                let mut total = 0i64;
                let mut i = 0i64;
                while i < n {
                    total = total.wrapping_add(i.wrapping_add(1));
                    i += 1;
                }
                total.wrapping_sub(n)
            },
        ),
    ];
    for (source, oracle) in cases {
        let program = compile(source);
        assert!(
            back_edges(main_function(&program)) >= 1,
            "the loop must survive: {source}"
        );
        for (n, seed) in [(0i64, 5i64), (1, -9), (17, 3), (100, 12345)] {
            let result = jit::execute_with_args(&program, &[n.to_string(), seed.to_string()])
                .unwrap();
            let expected = oracle(n, seed);
            assert_eq!(result, expected, "{source}: n {n}, seed {seed}");
        }
    }
}

/// The dynamic benchmark through the native backend: the trip count is
/// `i64::MAX`, so a surviving loop would run forever. The probe gets a
/// watchdog and its exact output is checked.
#[test]
fn the_call_loop_bench_closes_form_through_the_aot_backend() {
    let source = "fn inc(x i64) i64 { x + 1 }

fn twice(x i64) i64 { inc(inc(x)) }

fn mix(x, k i64) i64 { twice(x) * 3 + k }

fn main() i64 {
    let n = arg(0);
    let seed = arg(1);
    mut total = 0;
    for i in 0..n {
        total = total + mix(i + seed, seed)
    }
    total
}
";
    let dir = TempDir::new();
    fs::write(dir.0.join("call_loop.sg"), source).unwrap();
    let build = cli(&dir.0, &["build", "call_loop.sg", "-o", "program"]);
    assert!(build.status.success(), "{}", stderr(&build));
    let Some(output) = aot_run_with_timeout(
        &dir.0.join("program"),
        &["9223372036854775807", "12345"],
        10,
    ) else {
        panic!("aot probe timed out: the call loop was not eliminated");
    };
    assert_eq!(output, "-4611686018427437287\n");
}

/// Runs a program, killing it after `seconds` and reporting `None`; a loop
/// the pass missed would otherwise hang the suite instead of failing it.
fn aot_run_with_timeout(program: &Path, args: &[&str], seconds: u64) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(seconds);
    loop {
        match child.try_wait().unwrap() {
            Some(_) => {
                let mut stdout = String::new();
                child
                    .stdout
                    .take()
                    .unwrap()
                    .read_to_string(&mut stdout)
                    .unwrap();
                let mut stderr_buf = String::new();
                child
                    .stderr
                    .take()
                    .unwrap()
                    .read_to_string(&mut stderr_buf)
                    .unwrap();
                return Some(format!("{stdout}{stderr_buf}"));
            }
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                return None;
            }
            None => std::thread::sleep(std::time::Duration::from_millis(25)),
        }
    }
}

#[test]
fn affine_reductions_match_the_brute_force_oracle() {
    // Each body pairs with the (slope, offset) the oracle must use, because
    // the bodies spell the same reduction in different shapes.
    let bodies: &[(&str, &dyn Fn(i64, i64, i64, i64) -> i64)] = &[
        ("acc = acc + a*i + b;", &|n, a, b, s| reference(n, a, b, s)),
        ("acc = acc + b + a*i;", &|n, a, b, s| reference(n, a, b, s)),
        ("acc = a*i + acc + b;", &|n, a, b, s| reference(n, a, b, s)),
        ("acc = acc - a*i + b;", &|n, a, b, s| {
            reference(n, a.wrapping_neg(), b, s)
        }),
        ("acc = acc + i*a;", &|n, a, _b, s| reference(n, a, 0, s)),
        ("acc = acc + i + b;", &|n, _a, b, s| reference(n, 1, b, s)),
        ("acc = acc + (i - b) * a;", &|n, a, b, s| {
            reference(n, a, a.wrapping_mul(b).wrapping_neg(), s)
        }),
        ("acc = acc + -a*i;", &|n, a, _b, s| {
            reference(n, a.wrapping_neg(), 0, s)
        }),
        // Two stores to the accumulator in one trip are still affine.
        ("acc = acc + a*i; acc = acc + b;", &|n, a, b, s| {
            reference(n, a, b, s)
        }),
    ];
    let inputs = [
        (-3i64, 7i64, -5i64, 12345i64),
        (-1, 0, 0, -9),
        (0, 3, -7, 5),
        (1, 1, 1, 1),
        (2, -1, 2, -3),
        (3, i64::MAX, i64::MIN, 0),
        (5, 4611686018427387904, -4611686018427387904, 99),
        (8, i64::MIN, i64::MAX, i64::MIN),
        (17, 123456789, -987654321, 555),
        (100, 2, 3, 4),
        (1000, -7919, 104729, -1),
        (100000, 1099511628211, -3, 7),
    ];
    for (body, oracle) in bodies {
        let program = program_with(body);
        let main = main_function(&program);
        assert_eq!(back_edges(main), 0, "loop survived for body {body}");
        assert!(has_remainder(main), "closed form missing for body {body}");
        for (n, a, b, s) in inputs {
            let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
            let expected = oracle(n, a, b, s);
            assert_eq!(result, expected, "body {body}, n {n}, a {a}, b {b}, s {s}");
        }
    }
}

#[test]
fn huge_trip_counts_agree_with_exact_arithmetic() {
    let program = program_with("acc = acc + a*i + b;");
    assert_eq!(back_edges(main_function(&program)), 0);
    let cases = [
        (1i64 << 40, i64::MAX, -5, 12345),
        (1i64 << 62, 3037000499, 17, -42),
        (i64::MAX, i64::MAX, i64::MIN, 12345),
        (i64::MAX - 1, -i64::MAX, 2, i64::MIN),
        (i64::MAX, 0, 0, 5),
    ];
    for (n, a, b, s) in cases {
        let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
        assert_eq!(
            result,
            closed_form(n, a, b, s),
            "n {n}, a {a}, b {b}, s {s}"
        );
    }
}

/// The reduction for `n` is the one for `n - 1` plus the last iteration; for
/// trip counts no oracle can iterate, this property still binds the closed
/// form to the loop it replaced.
#[test]
fn huge_results_satisfy_the_recurrence() {
    let program = program_with("acc = acc + a*i + b;");
    let cases = [
        (1i64 << 45, 66237437i64, -1234567i64, 31313131i64),
        (1i64 << 62, -77, 1, i64::MIN / 3),
        (i64::MAX, i64::MAX / 3, -i64::MAX / 5, 123456789),
    ];
    for (n, a, b, s) in cases {
        let full = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
        let less = jit::execute_with_args(&program, &affine_args(n - 1, a, b, s)).unwrap();
        assert_eq!(
            full.wrapping_sub(less),
            a.wrapping_mul(n - 1).wrapping_add(b),
            "n {n}, a {a}, b {b}, s {s}"
        );
    }
}

#[test]
fn agrees_with_an_untransformable_reference_loop_in_the_same_program() {
    // The second loop writes two mutable locals besides its index, so the
    // pass must leave it alone: it keeps executing per iteration while the
    // first becomes a closed form. Equal results are then a real
    // loop-versus-formula comparison inside one program run.
    let source = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    let b = arg(2);
    let s = arg(3);
    mut acc = s;
    for i in 0..n { acc = acc + a*i + b }
    mut reference = s;
    mut tick = 0;
    for j in 0..n { reference = reference + a*j + b; tick = tick + 1 }
    acc - reference
}
";
    let program = compile(source);
    let main = main_function(&program);
    assert_eq!(back_edges(main), 1, "the reference loop must survive");
    for (n, a, b, s) in [
        (0i64, 3i64, -7i64, 5i64),
        (1, 1, 1, 1),
        (17, -7919, 104729, -1),
        (20000, 123456789, -987654321, 555),
    ] {
        assert_eq!(
            jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap(),
            0
        );
    }
}

#[test]
fn mutable_invariant_reads_materialize_as_local_loads() {
    // `seed` is a mutable local, so the closed form must re-read it rather
    // than reuse a stale SSA value; it never changes during the trip.
    let source = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    let b = arg(2);
    mut seed = arg(3);
    mut acc = 0;
    for i in 0..n { acc = acc + a*i + b + seed }
    acc
}
";
    let program = compile(source);
    assert_eq!(back_edges(main_function(&program)), 0);
    for (n, a, b, s) in [
        (0i64, 3i64, -7i64, 5i64),
        (4, 2, 3, 4),
        (1000, -7919, 104729, -12345),
        (99999, 1, 1, i64::MAX),
    ] {
        let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
        let expected = reference(n, a, b, 0).wrapping_add(s.wrapping_mul(n.max(0)));
        assert_eq!(result, expected, "n {n}, a {a}, b {b}, s {s}");
    }
}

/// Each of these loops must survive as a loop and keep computing the right
/// value; the pass only rewrites exactly the shape it can prove. The loop
/// statement replaces the template's whole `for`, so each case is free to
/// declare its own extra state.
#[test]
fn unsupported_loops_are_left_alone_and_stay_correct() {
    let cases: &[(&str, &dyn Fn(i64, i64, i64, i64) -> i64)] = &[
        // Non-zero start: only literal zero-based loops match.
        ("for i in 1..n { acc = acc + a*i + b }", &|n, a, b, s| {
            let mut acc = s;
            let mut i = 1i64;
            while i < n {
                acc = acc.wrapping_add(a.wrapping_mul(i).wrapping_add(b));
                i += 1;
            }
            acc
        }),
        // Quadratic in the index.
        ("for i in 0..n { acc = acc + a*i*i }", &|n, a, _b, s| {
            let mut acc = s;
            let mut i = 0i64;
            while i < n {
                acc = acc.wrapping_add(a.wrapping_mul(i).wrapping_mul(i));
                i += 1;
            }
            acc
        }),
        // The accumulator feeds itself multiplicatively.
        ("for i in 0..n { acc = acc*2 + a*i }", &|n, a, _b, s| {
            let mut acc = s;
            let mut i = 0i64;
            while i < n {
                acc = acc.wrapping_mul(2).wrapping_add(a.wrapping_mul(i));
                i += 1;
            }
            acc
        }),
        // A second mutated local in the body.
        (
            "mut tick = 0; for i in 0..n { acc = acc + a*i + b; tick = tick + 1 }",
            &|n, a, b, s| reference(n, a, b, s),
        ),
        // The bound is a mutable local changed inside the body: the trip
        // count is still the entry snapshot, which the pass must not guess.
        (
            "mut m = arg(0); for i in 0..m { acc = acc + a*i + b; m = m - 1 }",
            &|n, a, b, s| reference(n, a, b, s),
        ),
        // Division in the body may trap, so the loop must run it.
        (
            "for i in 0..n { acc = acc + (a*i + b) / 3 }",
            &|n, a, b, s| {
                let mut acc = s;
                let mut i = 0i64;
                while i < n {
                    let term = a.wrapping_mul(i).wrapping_add(b);
                    acc = acc.wrapping_add(term.wrapping_div(3));
                    i += 1;
                }
                acc
            },
        ),
        // A buffer store in the body is a visible mutation the pass must
        // keep; dropping it would change ownership and memory.
        (
            "mut buf = buffer(2, 0); for i in 0..n { acc = acc + a*i + b; buf[0] = acc }",
            &|n, a, b, s| reference(n, a, b, s),
        ),
    ];
    for (statement, oracle) in cases {
        let source = TEMPLATE.replace("for i in 0..n { {body} }", statement);
        let program = compile(&source);
        assert!(
            back_edges(main_function(&program)) >= 1,
            "the loop must survive: {statement}"
        );
        for (n, a, b, s) in [(0i64, 3i64, -7i64, 5i64), (7, -2, 11, -13), (100, 5, 6, 7)] {
            let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
            let expected = oracle(n, a, b, s);
            assert_eq!(result, expected, "{statement}: n {n}, a {a}, b {b}, s {s}");
        }
    }
}

#[test]
fn sequential_and_nested_loops_rewrite_the_supported_parts() {
    // Two independent reductions after each other: both become closed forms.
    let sequential = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    let b = arg(2);
    let s = arg(3);
    mut first = s;
    for i in 0..n { first = first + a*i + b }
    mut second = s;
    for j in 0..n { second = second + b*j + a }
    first - second + a*n
}
";
    let program = compile(sequential);
    assert_eq!(back_edges(main_function(&program)), 0);
    for (n, a, b, s) in [(0i64, 3i64, -7i64, 5i64), (50, 2, 3, 4)] {
        let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
        let expected = reference(n, a, b, s) - reference(n, b, a, s) + a.wrapping_mul(n);
        assert_eq!(result, expected);
    }

    // An inner affine loop nested in an unsupported outer loop: only the
    // inner one may become a closed form, and the result must stay exact.
    let nested = "fn main() i64 {
    let n = arg(0);
    let a = arg(1);
    let b = arg(2);
    let s = arg(3);
    mut acc = s;
    for i in 0..n {
        for j in 0..a { acc = acc + j }
        acc = acc + b
    }
    acc
}
";
    let program = compile(nested);
    assert!(back_edges(main_function(&program)) >= 1, "outer loop stays");
    for (n, a, b, s) in [(0i64, 3i64, -7i64, 5i64), (10, 7, -2, 123)] {
        let result = jit::execute_with_args(&program, &affine_args(n, a, b, s)).unwrap();
        let mut acc = s;
        let mut i = 0i64;
        while i < n {
            let mut j = 0i64;
            while j < a {
                acc = acc.wrapping_add(j);
                j += 1;
            }
            acc = acc.wrapping_add(b);
            i += 1;
        }
        assert_eq!(result, acc, "n {n}, a {a}, b {b}, s {s}");
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "sang-v2-affine-{}-{unique}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        TempDir(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sangc"))
        .arg("v2")
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The same affine program through the JIT `run` and the native `build`
/// backend: both must print what the oracle computes.
#[test]
fn affine_results_agree_across_backends() {
    let dir = TempDir::new();
    fs::write(
        dir.0.join("main.sg"),
        TEMPLATE.replace("{body}", "acc = acc + a*i + b;"),
    )
    .unwrap();
    for (n, a, b, s) in [
        (100i64, 3i64, -7i64, 5i64),
        (0, 1, 1, 42),
        (1000000, 12, -34, 56),
    ] {
        let expected = format!("{}\n", reference(n, a, b, s));
        let run = cli(
            &dir.0,
            &[
                "run",
                "main.sg",
                "--",
                &n.to_string(),
                &a.to_string(),
                &b.to_string(),
                &s.to_string(),
            ],
        );
        assert!(run.status.success(), "{}", stderr(&run));
        assert_eq!(stdout(&run), expected, "jit run for n {n}");

        let build = cli(&dir.0, &["build", "main.sg", "-o", "program"]);
        assert!(build.status.success(), "{}", stderr(&build));
        let aot = Command::new(dir.0.join("program"))
            .args([n.to_string(), a.to_string(), b.to_string(), s.to_string()])
            .output()
            .unwrap();
        assert!(aot.status.success(), "{}", stderr(&aot));
        assert_eq!(stdout(&aot), expected, "aot run for n {n}");
    }
}
