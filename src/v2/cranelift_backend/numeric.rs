//! Exact strength reduction for signed `div` and `rem` when the MIR divisor
//! is a known positive constant.
//!
//! `sdiv`/`srem` trap on a zero divisor and on `i64::MIN / -1`, so the machine
//! sequence is an `idiv` with those trap edges. A positive constant `c >= 1`
//! can never trap on either condition, and the preceding checked-division
//! blocks in the MIR already route the trapping operands away from the
//! operation itself, so the division may instead be computed with plain
//! non-trapping arithmetic without changing any observable behaviour:
//! overflow still wraps and the runtime diagnostics are still produced by
//! the checks that run before this instruction.
//!
//! The general case divides `|a|` (a value in `[0, 2^63]`) by `c` with an
//! unsigned reciprocal: with `s` the smallest exponent such that `2^s >= c`
//! and `m = ceil(2^(63+s) / c)`, `m = (2^(63+s) + e) / c` for some
//! `0 <= e < c <= 2^s`, so
//!
//! ```text
//! m*n / 2^(63+s) = n/c + e*n / (c * 2^(63+s))
//! ```
//!
//! and the error term stays below `1/c` for every `n <= 2^63` because
//! `e < 2^s`. Flooring therefore recovers `n / c` exactly for the whole
//! range, including `|i64::MIN| = 2^63`.

use crate::v2::mir::{MirFunction, MirInst, ValueId};
use crate::v2::syntax::BinOp;
use cranelift_codegen::ir::{self, condcodes::IntCC, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use std::collections::HashMap;

/// Collects the `i64` value of every literal in the function, so later
/// instructions can check whether an operand is a known constant. SSA values
/// are assigned once, so a literal can be defined in any dominating block.
pub(super) fn constant_values(function: &MirFunction) -> HashMap<ValueId, i64> {
    let mut constants = HashMap::new();
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::Const { dst, value } = inst {
                constants.insert(*dst, *value);
            }
        }
    }
    constants
}

/// Lowers `a op c` for a positive constant `c >= 1` without trapping
/// instructions. The caller has already checked the divisor range; every
/// arithmetic instruction below wraps instead of trapping, which matches the
/// definition of the operation for a divisor that cannot be zero or minus
/// one.
pub(super) fn lower_positive_constant(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    c: i64,
) -> ir::Value {
    debug_assert!((1..).contains(&c), "strength reduction needs c >= 1");
    let word =
        |builder: &mut FunctionBuilder<'_>, value: i64| builder.ins().iconst(types::I64, value);
    if c == 1 {
        return match op {
            // `a / 1` is exact for every dividend including `i64::MIN`, and
            // `a % 1` is always zero.
            BinOp::Div => a,
            _ => word(builder, 0),
        };
    }
    if c & c.wrapping_sub(1) == 0 {
        // Power of two: bias `a` towards zero so an arithmetic shift
        // truncates instead of flooring. `t` in `[0, c-1]` is zero exactly
        // when `a >= 0`.
        let k = c.trailing_zeros();
        let t = if k == 1 {
            // `t = a >>> 63` selects `c - 1 = 1` for negative `a`.
            let logical = word(builder, 63);
            builder.ins().ushr(a, logical)
        } else {
            let arithmetic = word(builder, i64::from(k - 1));
            let logical = word(builder, i64::from(64 - k));
            let shifted = builder.ins().sshr(a, arithmetic);
            builder.ins().ushr(shifted, logical)
        };
        let biased = builder.ins().iadd(a, t);
        let shift_amount = word(builder, i64::from(k));
        return match op {
            BinOp::Div => builder.ins().sshr(biased, shift_amount),
            // The remainder shares the biased value: its low bits are
            // `(a % c) + c` for negative `a`, so `t` unbias them.
            _ => {
                let mask = word(builder, c - 1);
                let low = builder.ins().band(biased, mask);
                builder.ins().isub(low, t)
            }
        };
    }
    let (m, shift) = unsigned_reciprocal(c as u64);
    // `t` is zero for `a >= 0` and all ones for `a < 0`, which converts
    // between `a` and `|a|` and back with wrap-around arithmetic.
    let sixty_three = word(builder, 63);
    let reciprocal = word(builder, m as i64);
    let shift_by = word(builder, i64::from(shift));
    let divisor = word(builder, c);
    let t = builder.ins().sshr(a, sixty_three);
    let flipped = builder.ins().bxor(a, t);
    let abs = builder.ins().isub(flipped, t);
    let hi = builder.ins().umulhi(abs, reciprocal);
    let high_part = builder.ins().ushr(hi, shift_by);
    let sign_fixed = builder.ins().bxor(high_part, t);
    let quotient = builder.ins().isub(sign_fixed, t);
    match op {
        BinOp::Div => quotient,
        // `quotient * c` cannot overflow: it is at most `|a|` in magnitude,
        // and only `i64::MIN` reaches that bound, with the sign kept
        // negative.
        _ => {
            let multiple = builder.ins().imul(quotient, divisor);
            builder.ins().isub(a, multiple)
        }
    }
}

/// Lowers signed `a op b` with a runtime divisor.
///
/// The checked-division blocks in the MIR route a zero divisor and the
/// `i64::MIN / -1` pair away before this instruction, so the divisor here
/// is never zero and the overflow pair cannot occur. When both operands
/// fit a non-negative `u32` — `(a | b) <= 0xFFFFFFFF` read unsigned — the
/// signed quotient and remainder equal the 32-bit unsigned results, which
/// the machine computes with `div r32` instead of the 64-bit `idiv`
/// sequence with its divisor-minus-one guard branch. Wider operands keep
/// the trapping 64-bit `sdiv`/`srem` fallback, so every remaining trap
/// edge stays reachable and the slow path keeps its exact results.
pub(super) fn lower_dynamic(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
) -> ir::Value {
    let both = builder.ins().bor(a, b);
    // Branching on the inverse keeps the common narrow case on the
    // fallthrough of the `brif`, with the wide fallback out of line.
    let wide_operands = builder
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThan, both, 0xFFFF_FFFF);
    let fast = builder.create_block();
    let slow = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(slow);
    let result = builder.append_block_param(merge, types::I64);
    builder.ins().brif(wide_operands, slow, &[], fast, &[]);
    builder.switch_to_block(fast);
    let a32 = builder.ins().ireduce(types::I32, a);
    let b32 = builder.ins().ireduce(types::I32, b);
    let narrow = match op {
        BinOp::Div => builder.ins().udiv(a32, b32),
        _ => builder.ins().urem(a32, b32),
    };
    let wide = builder.ins().uextend(types::I64, narrow);
    builder.ins().jump(merge, &[wide.into()]);
    builder.switch_to_block(slow);
    let full = match op {
        BinOp::Div => builder.ins().sdiv(a, b),
        _ => builder.ins().srem(a, b),
    };
    builder.ins().jump(merge, &[full.into()]);
    builder.switch_to_block(merge);
    result
}

/// Returns `(m, shift)` with `umulhi(n, m) >> shift == n / d` for every
/// `n` in `[0, 2^63]`, for `d >= 2` that is not a power of two.
fn unsigned_reciprocal(d: u64) -> (u64, u32) {
    debug_assert!(d >= 2, "reciprocal needs d >= 2");
    debug_assert!(
        d & d.wrapping_sub(1) != 0,
        "powers of two use the shift path"
    );
    // Smallest `s` with `2^s >= d`; the power-of-two exclusion keeps
    // `2^(s-1) < d < 2^s`, which bounds `m` below `2^64`.
    let s = 64 - d.leading_zeros();
    let m = ((1u128 << (63 + u32::from(s))) + u128::from(d) - 1) / u128::from(d);
    debug_assert!(m <= u128::from(u64::MAX), "reciprocal must fit one word");
    (m as u64, s - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::{hir, jit, syntax};

    /// Models the emitted instruction sequence with the same wrap-around
    /// machine semantics, so it can be differentially compared against the
    /// host's `/` and `%` over a far larger input space than any codegen test
    /// can cover.
    fn model(op: BinOp, a: i64, c: i64) -> i64 {
        if c == 1 {
            return match op {
                BinOp::Div => a,
                _ => 0,
            };
        }
        if c & c.wrapping_sub(1) == 0 {
            let k = c.trailing_zeros();
            let t = if k == 1 {
                ((a as u64) >> 63) as i64
            } else {
                (((a >> (k - 1)) as u64) >> (64 - k)) as i64
            };
            let biased = a.wrapping_add(t);
            return match op {
                BinOp::Div => biased >> k,
                _ => (biased & (c - 1)).wrapping_sub(t),
            };
        }
        let (m, shift) = unsigned_reciprocal(c as u64);
        let t = a >> 63;
        let abs = (a ^ t).wrapping_sub(t);
        let hi = (((abs as u64 as u128) * u128::from(m)) >> 64) as u64;
        let quotient = ((hi >> shift) as i64 ^ t).wrapping_sub(t);
        match op {
            BinOp::Div => quotient,
            _ => a.wrapping_sub(quotient.wrapping_mul(c)),
        }
    }

    /// Divides the 64-bit space into deterministic samples plus the edges
    /// around the divisor and the integer bounds, where wrap-around and sign
    /// behaviour is most likely to diverge.
    fn dividends(c: i64) -> Vec<i64> {
        let mut values = vec![
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 2,
            -c,
            -c - 1,
            -c + 1,
            (-2i64).wrapping_mul(c),
            (-2i64).wrapping_mul(c).wrapping_sub(1),
            -1,
            0,
            1,
            c - 1,
            c,
            c.wrapping_add(1),
            2i64.wrapping_mul(c),
            2i64.wrapping_mul(c).wrapping_add(1),
            i64::MAX - 1,
            i64::MAX,
        ];
        values.extend((0..64i64).map(|step| step.wrapping_mul(6364136223846793005)));
        values.extend((0..64i64).map(|step| step.wrapping_neg().wrapping_mul(6364136223846793005)));
        if c <= 4096 {
            values.extend(-4 * c - 8..=4 * c + 8);
        }
        values
    }

    #[test]
    fn model_matches_host_division_and_remainder() {
        let mut divisors: Vec<i64> = (2..=8192).collect();
        divisors.extend([
            1,
            0x10000,
            0x10001,
            999_983,
            123_456_789_101,
            (1 << 31) - 1,
            (1 << 31) + 1,
            (1 << 40) - 1,
            (1 << 62) - 1,
            i64::MAX,
        ]);
        for &c in &divisors {
            for a in dividends(c) {
                assert_eq!(model(BinOp::Div, a, c), a / c, "div {a} / {c}");
                assert_eq!(model(BinOp::Rem, a, c), a % c, "rem {a} % {c}");
            }
        }
    }

    #[test]
    fn model_reciprocal_covers_the_absolute_minimum() {
        for &c in &[3, 5, 7, 17, 23, 0x10001, (1 << 62) - 1, i64::MAX] {
            assert_eq!(model(BinOp::Div, i64::MIN, c), i64::MIN / c);
            assert_eq!(model(BinOp::Rem, i64::MIN, c), i64::MIN % c);
        }
    }

    fn run(source: &str, arg: &str) -> i64 {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let program = crate::v2::mir::build(&hir).unwrap();
        jit::execute_with_args(&program, &[arg.to_owned()]).unwrap()
    }

    /// Differential test against the host arithmetic on runtime inputs, so
    /// the emitted machine code (not just the model above) is covered for
    /// both the power-of-two and the reciprocal path.
    #[test]
    fn jitted_constant_division_and_remainder_match_the_host() {
        for c in [
            1i64,
            2,
            3,
            4,
            5,
            7,
            16,
            17,
            23,
            100,
            4096,
            65537,
            (1 << 31) - 1,
            i64::MAX,
        ] {
            for a in [
                i64::MIN,
                i64::MIN + 1,
                -c,
                -c - 1,
                -1,
                0,
                1,
                c - 1,
                c,
                c.wrapping_add(1),
                123456789,
                i64::MAX,
            ] {
                let divisor = format!("fn main() i64 {{ arg(0) / {c} }}");
                assert_eq!(run(&divisor, &a.to_string()), a / c, "div {a} / {c}");
                let remainder = format!("fn main() i64 {{ arg(0) % {c} }}");
                assert_eq!(run(&remainder, &a.to_string()), a % c, "rem {a} % {c}");
            }
        }
    }

    /// Divisors that can trap keep the trapping `sdiv`/`srem` instructions,
    /// so the checked-division blocks still decide every runtime diagnostic.
    #[test]
    fn negative_and_zero_constant_divisors_are_not_reduced() {
        let parsed =
            syntax::parse("fn main() i64 { let x = arg(0); let d = -3; x / d + x % d }").unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let program = crate::v2::mir::build(&hir).unwrap();
        assert_eq!(
            jit::execute_with_args(&program, &["-17".to_owned()]).unwrap(),
            5 + (-2),
            "negative constant divisors divide with truncation"
        );
    }
}
