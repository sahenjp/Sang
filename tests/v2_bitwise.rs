use sangc::v2::{cli::analyze, format, mir::MirInst, syntax::BinOp};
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
        "sang-bitwise-{}-{}",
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
fn positive_and_negative_masks_match_in_run_and_aot() {
    let source = r#"
fn mix(a i64, b i64, mask i64) i64 {
    let anded = bit_and(a, mask)
    let ored = bit_or(anded, b)
    bit_xor(ored, mask)
}

fn main() i64 {
    let a = arg(0)
    let b = arg(1)
    let mask = arg(2)
    mix(a, b, mask)
}
"#;

    let cases: &[(i64, i64, i64)] = &[
        // Positive masks and operands
        (0, 0, 0),
        (0x1234_5678, 0x0f0f_00ff, 0x00ff_ffff),
        (
            0x7fff_ffff_ffff_ffff,
            0x1555_5555_5555_5555,
            0x0fff_ffff_ffff_ffff,
        ),
        // Negative masks (all-ones, high-bit masks, aligned masks)
        (0x1234_5678, 0x00ff_00ff, -1),
        (0x1234_5678, 0x0000_000f, -16),
        (-123456789, 42, -1),
        (-123456789, -987654321, -256),
        // Positive mask applied to negative values (clears sign bit)
        (-1, 0, 255),
        (-42, 7, 0x0fff_ffff),
        // Extremes around i64::MIN and i64::MAX
        (i64::MIN, 1, -1),
        (i64::MIN, i64::MAX, -1),
        (i64::MAX, i64::MIN, i64::MIN),
        (i64::MIN, 0, i64::MAX),
    ];

    for &(a, b, mask) in cases {
        let expected = ((a & mask) | b) ^ mask;
        let a_s = a.to_string();
        let b_s = b.to_string();
        let m_s = mask.to_string();
        both(source, &[&a_s, &b_s, &m_s], &format!("{expected}\n"));
    }
}

#[test]
fn constant_and_dynamic_identities_agree_in_run_and_aot() {
    let source = r#"
fn dynamic_identities(x i64) i64 {
    let a = bit_and(x, -1)
    let b = bit_and(-1, x)
    let c = bit_and(x, 0)
    let d = bit_and(0, x)
    let e = bit_and(x, x)
    let f = bit_or(x, 0)
    let g = bit_or(0, x)
    let h = bit_or(x, -1)
    let i = bit_or(-1, x)
    let j = bit_or(x, x)
    let k = bit_xor(x, 0)
    let l = bit_xor(0, x)
    let m = bit_xor(x, x)
    let n = bit_xor(x, -1)
    a + b + c + d + e + f + g + h + i + j + k + l + m + n
}

fn constant_folded() i64 {
    let p = bit_and(240, 170)
    let q = bit_or(-16, 5)
    let r = bit_xor(-1, 255)
    let s = bit_and(-9223372036854775808, -1)
    let t = bit_xor(s, -9223372036854775808)
    p + q + r + t
}

fn main() i64 {
    dynamic_identities(arg(0)) + constant_folded()
}
"#;

    let const_part =
        (240_i64 & 170) + (-16_i64 | 5) + (-1_i64 ^ 255) + ((i64::MIN & -1) ^ i64::MIN);
    for x in [0_i64, 1, -1, 42, -1337, 0x00ff_00ff] {
        let dyn_part = x
            .wrapping_add(x)
            .wrapping_add(0)
            .wrapping_add(0)
            .wrapping_add(x)
            .wrapping_add(x)
            .wrapping_add(x)
            .wrapping_add(-1)
            .wrapping_add(-1)
            .wrapping_add(x)
            .wrapping_add(x)
            .wrapping_add(x)
            .wrapping_add(0)
            .wrapping_add(x ^ -1);
        let expected = dyn_part.wrapping_add(const_part);
        let x_s = x.to_string();
        both(source, &[&x_s], &format!("{expected}\n"));
    }
}

#[test]
fn bitwise_builtins_lower_inline_without_runtime_calls_and_fold_identities() {
    let dynamic_src = r#"
fn kernel(a i64, b i64) i64 {
    bit_xor(bit_or(a, b), bit_and(a, b))
}

fn main() i64 {
    kernel(arg(0), arg(1))
}
"#;
    let analysis = analyze(dynamic_src).unwrap();
    assert!(
        analysis.mir.externs.is_empty(),
        "bitwise builtins must not require extern symbols"
    );
    let kernel = analysis
        .mir
        .functions
        .iter()
        .find(|f| f.name == "kernel")
        .unwrap();
    let mut ops = Vec::new();
    for block in &kernel.blocks {
        for inst in &block.instructions {
            assert!(
                !matches!(inst, MirInst::Call { .. }),
                "bitwise builtins must lower inline, found call: {inst:?}"
            );
            if let MirInst::Binary { op, .. } = inst {
                ops.push(*op);
            }
        }
    }
    assert!(ops.contains(&BinOp::BitAnd));
    assert!(ops.contains(&BinOp::BitOr));
    assert!(ops.contains(&BinOp::BitXor));

    let folded_src = r#"
fn folded(x i64) i64 {
    let dead = bit_and(x, 12345)
    let a = bit_and(x, -1)
    let b = bit_or(a, 0)
    let c = bit_xor(b, 0)
    let z = bit_xor(c, c)
    let k = bit_and(255, -16)
    c + z + k + bit_and(x, 0) + bit_or(x, -1)
}

fn main() i64 {
    folded(arg(0))
}
"#;
    let folded_analysis = analyze(folded_src).unwrap();
    let folded_fn = folded_analysis
        .mir
        .functions
        .iter()
        .find(|f| f.name == "folded")
        .unwrap();
    for block in &folded_fn.blocks {
        for inst in &block.instructions {
            assert!(
                !matches!(
                    inst,
                    MirInst::Binary {
                        op: BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor,
                        ..
                    }
                ),
                "expected all identity/dead/constant bitwise ops to simplify away, found {inst:?}"
            );
        }
    }
}

#[test]
fn myers_style_bit_parallel_loop_runs_in_run_and_aot() {
    let source = r#"
fn step(mask i64, pv_in i64, mv_in i64, eq i64) i64 {
    mut pv = pv_in
    mut mv = mv_in
    mut acc = 0
    for i in 0..8 {
        let xv = bit_or(eq, mv)
        let carry = bit_and(eq, pv) + pv
        let xh = bit_and(mask, bit_or(bit_xor(carry, pv), eq))
        let ph = bit_or(mv, mask - bit_or(xh, pv))
        let mh = bit_and(pv, xh)
        acc = bit_xor(acc, ph + mh + i)
        let sp = bit_and(mask, ph + ph + 1)
        let sm = bit_and(mask, mh + mh)
        pv = bit_or(sm, mask - bit_or(xv, sp))
        mv = bit_and(sp, xv)
    }
    bit_xor(acc, bit_or(pv, mv))
}

fn main() i64 {
    step(arg(0), arg(1), arg(2), arg(3))
}
"#;

    let mask: i64 = (1_i64 << 20) - 1;
    let mut pv = mask;
    let mut mv = 0_i64;
    let eq = 0x5_5555_i64;
    let mut acc = 0_i64;
    for i in 0..8_i64 {
        let xv = eq | mv;
        let carry = (eq & pv).wrapping_add(pv);
        let xh = mask & ((carry ^ pv) | eq);
        let ph = mv | (mask - (xh | pv));
        let mh = pv & xh;
        acc ^= ph.wrapping_add(mh).wrapping_add(i);
        let sp = mask & ph.wrapping_add(ph).wrapping_add(1);
        let sm = mask & mh.wrapping_add(mh);
        pv = sm | (mask - (xv | sp));
        mv = sp & xv;
    }
    let expected = acc ^ (pv | mv);
    let args = [
        mask.to_string(),
        mask.to_string(),
        "0".to_owned(),
        eq.to_string(),
    ];
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    both(source, &refs, &format!("{expected}\n"));
}

#[test]
fn rejects_wrong_types_arity_generics_and_collisions() {
    for name in ["bit_and", "bit_or", "bit_xor"] {
        // Wrong argument types in first and second position.
        for bad in [
            format!("fn main() i64 {{ {name}(true, 1) }}"),
            format!("fn main() i64 {{ {name}(1, false) }}"),
            format!("fn main() i64 {{ {name}(1.5, 1) }}"),
            format!("fn main() i64 {{ {name}(1, 2.5) }}"),
            format!(r#"fn main() i64 {{ {name}("a", 1) }}"#),
            format!(r#"fn main() i64 {{ {name}(1, "b") }}"#),
            format!("fn main() i64 {{ let b = buffer(2, 0); {name}(b, 1) }}"),
            format!("fn main() i64 {{ let b = buffer(2, 0); {name}(1, b) }}"),
            format!("struct S {{ x i64 }}\nfn main() i64 {{ {name}(S {{ x: 1 }}, 2) }}"),
        ] {
            let err = analyze(&bad)
                .err()
                .unwrap_or_else(|| panic!("expected type error for: {bad}"));
            assert!(
                err.message.contains("expects i64"),
                "unexpected error for `{bad}`: {}",
                err.message
            );
        }

        // Wrong arity.
        for bad in [
            format!("fn main() i64 {{ {name}() }}"),
            format!("fn main() i64 {{ {name}(1) }}"),
            format!("fn main() i64 {{ {name}(1, 2, 3) }}"),
        ] {
            let err = analyze(&bad)
                .err()
                .unwrap_or_else(|| panic!("expected arity error for: {bad}"));
            assert!(
                err.message.contains("expects 2 arguments"),
                "unexpected error for `{bad}`: {}",
                err.message
            );
        }

        // Non-generic builtin rejects explicit type arguments.
        let generic_err = analyze(&format!("fn main() i64 {{ {name}<i64>(1, 2) }}"))
            .err()
            .unwrap();
        assert!(
            generic_err.message.contains("is not generic"),
            "unexpected error: {}",
            generic_err.message
        );

        // Builtin name collisions for functions and bindings.
        let fn_err = analyze(&format!(
            "fn {name}(a i64, b i64) i64 {{ a + b }}\nfn main() i64 {{ 0 }}"
        ))
        .err()
        .unwrap();
        assert!(
            fn_err.message.contains("collides with a builtin"),
            "unexpected error: {}",
            fn_err.message
        );

        let bind_err = analyze(&format!("fn main() i64 {{ let {name} = 1; {name} }}"))
            .err()
            .unwrap();
        assert!(
            bind_err.message.contains("collides with a builtin"),
            "unexpected error: {}",
            bind_err.message
        );

        // Result type is i64, not bool.
        let ret_err = analyze(&format!(
            "fn f(a i64, b i64) bool {{ {name}(a, b) }}\nfn main() i64 {{ 0 }}"
        ))
        .err()
        .unwrap();
        assert!(
            ret_err.message.contains("returns bool, got i64"),
            "unexpected error: {}",
            ret_err.message
        );
    }
}
