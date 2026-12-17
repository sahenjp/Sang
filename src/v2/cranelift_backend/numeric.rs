//! Lowering for signed division and remainder. The checked-division MIR
//! routes both zero divisors and the overflow pair `(i64::MIN, -1)` to
//! their runtime diagnostics before the arithmetic instruction.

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

/// Lowers integer `Add`, `Sub`, `Mul`, `BitAnd`, `BitOr`, `BitXor` with
/// algebraic identities and power-of-two multiplication strength reduction.
pub(super) fn lower_int_binary(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
    left_const: Option<i64>,
    right_const: Option<i64>,
) -> ir::Value {
    match op {
        BinOp::Add => match (left_const, right_const) {
            (_, Some(0)) => a,
            (Some(0), _) => b,
            _ => builder.ins().iadd(a, b),
        },
        BinOp::Sub => match (left_const, right_const) {
            (_, Some(0)) => a,
            (Some(0), _) => builder.ins().ineg(b),
            _ => builder.ins().isub(a, b),
        },
        BinOp::Mul => lower_mul(builder, a, b, left_const, right_const),
        BinOp::BitAnd => match (left_const, right_const) {
            (Some(0), _) | (_, Some(0)) => builder.ins().iconst(types::I64, 0),
            (_, Some(-1)) => a,
            (Some(-1), _) => b,
            _ => builder.ins().band(a, b),
        },
        BinOp::BitOr => match (left_const, right_const) {
            (_, Some(0)) => a,
            (Some(0), _) => b,
            (Some(-1), _) | (_, Some(-1)) => builder.ins().iconst(types::I64, -1),
            _ => builder.ins().bor(a, b),
        },
        BinOp::BitXor => match (left_const, right_const) {
            (_, Some(0)) => a,
            (Some(0), _) => b,
            _ => builder.ins().bxor(a, b),
        },
        _ => unreachable!("lower_int_binary called with non-arithmetic/bitwise op"),
    }
}

/// Strength-reduces `i64` multiplication by constants (`0`, `1`, `-1`, `±2^k`).
pub(super) fn lower_mul(
    builder: &mut FunctionBuilder<'_>,
    a: ir::Value,
    b: ir::Value,
    left_const: Option<i64>,
    right_const: Option<i64>,
) -> ir::Value {
    let (other, c) = match (left_const, right_const) {
        (_, Some(c)) => (a, c),
        (Some(c), _) => (b, c),
        (None, None) => return builder.ins().imul(a, b),
    };
    if c == 0 {
        return builder.ins().iconst(types::I64, 0);
    }
    if c == 1 {
        return other;
    }
    if c == -1 {
        return builder.ins().ineg(other);
    }
    if c == i64::MIN {
        // Wrapping `x * (-2^63) == x << 63` in two's complement.
        return builder.ins().ishl_imm_u(other, 63);
    }
    if c > 0 && (c as u64).is_power_of_two() {
        return builder
            .ins()
            .ishl_imm_u(other, i64::from(c.trailing_zeros()));
    }
    if c < 0 && ((-c) as u64).is_power_of_two() {
        let shifted = builder
            .ins()
            .ishl_imm_u(other, i64::from((-c).trailing_zeros()));
        return builder.ins().ineg(shifted);
    }
    builder.ins().imul(a, b)
}

/// Lowers a known nonzero divisor after the MIR checks.
pub(super) fn lower_constant(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    c: i64,
    nonnegative: bool,
) -> ir::Value {
    debug_assert_ne!(c, 0);
    let word =
        |builder: &mut FunctionBuilder<'_>, value: i64| builder.ins().iconst(types::I64, value);
    if c == i64::MIN {
        // Only MIN has magnitude large enough for a nonzero quotient.
        let min = word(builder, c);
        let equal = builder.ins().icmp(IntCC::Equal, a, min);
        return match op {
            BinOp::Div => builder.ins().uextend(types::I64, equal),
            _ => {
                let zero = word(builder, 0);
                builder.ins().select(equal, zero, a)
            }
        };
    }
    if c == -1 {
        return match op {
            BinOp::Div => builder.ins().ineg(a),
            _ => word(builder, 0),
        };
    }
    if c < 0 {
        // Cranelift's constant-divisor rules use a shift or signed reciprocal.
        let divisor = word(builder, c);
        return lower_signed(builder, op, a, divisor);
    }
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
        if nonnegative {
            return match op {
                BinOp::Div => builder.ins().ushr_imm_u(a, i64::from(k)),
                _ => {
                    let mask = word(builder, c - 1);
                    builder.ins().band(a, mask)
                }
            };
        }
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
    // A signed high multiply avoids converting the dividend to a
    // magnitude and back. Large multipliers need one extra add because
    // their signed representation is smaller by exactly 2^64.
    let (m, shift) = signed_reciprocal(c as u64);
    let reciprocal = word(builder, m);
    // The same reciprocal is exact on [0, MAX]. Interpret its bits as
    // unsigned so neither the high product nor the result needs correction.
    if nonnegative {
        let high = builder.ins().umulhi(a, reciprocal);
        let quotient = builder.ins().ushr_imm_u(high, i64::from(shift));
        if op == BinOp::Div {
            return quotient;
        }
        let divisor = word(builder, c);
        let multiple = builder.ins().imul(quotient, divisor);
        return builder.ins().isub(a, multiple);
    }
    let high = builder.ins().smulhi(a, reciprocal);
    let product = if m < 0 {
        builder.ins().iadd(high, a)
    } else {
        high
    };
    let floor = builder.ins().sshr_imm_u(product, i64::from(shift));
    match op {
        BinOp::Div => {
            let sign = builder.ins().ushr_imm_u(a, 63);
            builder.ins().iadd(floor, sign)
        }
        _ => {
            // Compute the sign correction independently of the multiply.
            let divisor = word(builder, c);
            let sign = builder.ins().sshr_imm_u(a, 63);
            let correction = builder.ins().band(sign, divisor);
            let biased = builder.ins().isub(a, correction);
            let multiple = builder.ins().imul(floor, divisor);
            builder.ins().isub(biased, multiple)
        }
    }
}

/// Lowers signed `a op b` with a runtime divisor. Width specialization needs
/// a data-dependent CFG whose control and merge cost is workload-dependent,
/// while loop-invariant divisors are strength-reduced before this path.
pub(super) fn lower_dynamic(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
) -> ir::Value {
    lower_signed(builder, op, a, b)
}
/// Emits the full-width signed operation after the language-level checks.
pub(super) fn lower_signed(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
) -> ir::Value {
    match op {
        BinOp::Div => builder.ins().sdiv(a, b),
        _ => builder.ins().srem(a, b),
    }
}

/// For P = 2^(64+s), choose the smallest shift with M = ceil(P/d)
/// and 0 < M*d - P < 2^(s+1). The error in a*M/P relative to a/d is
/// then strictly below 1/d for every signed word, including MIN. Flooring
/// gives truncation for nonnegative a and truncation minus one for negative
/// a (even for exact multiples, since rounding M upwards is strict).
/// At s = floor(log2(d)), the error bound exceeds d and M fits in u64.
/// Power-of-two divisors have a separate exact shift path.
fn signed_reciprocal(d: u64) -> (i64, u32) {
    debug_assert!(d > 1 && !d.is_power_of_two() && d <= i64::MAX as u64);
    let d = u128::from(d);
    for shift in 0..=d.ilog2() {
        let scale = 1u128 << (64 + shift);
        let m = scale / d + 1;
        if m * d - scale < 2u128 << shift {
            debug_assert!(m <= u128::from(u64::MAX));
            return (m as i64, shift);
        }
    }
    unreachable!("the largest shift always satisfies the error bound")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::{hir, jit, syntax};

    /// Models the emitted instruction sequence with the same wrap-around
    /// machine semantics, so it can be differentially compared against the
    /// host's `/` and `%` over a far larger input space than any codegen test
    /// can cover.
    fn model(c: i64) -> impl Fn(BinOp, i64) -> i64 {
        let reciprocal = (!(c as u64).is_power_of_two()).then(|| signed_reciprocal(c as u64));
        move |op, a| {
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
            let (m, shift) = reciprocal.unwrap();
            let high = ((i128::from(a) * i128::from(m)) >> 64) as i64;
            let product = if m < 0 { high.wrapping_add(a) } else { high };
            let floor = product >> shift;
            match op {
                BinOp::Div => floor + i64::from(a < 0),
                _ => a
                    .wrapping_sub((a >> 63) & c)
                    .wrapping_sub(floor.wrapping_mul(c)),
            }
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
        // Include large odd and even divisors across the word, especially
        // values immediately above and below every power of two.
        for k in 2..=62 {
            divisors.extend([(1i64 << k) - 1, (1i64 << k) + 1]);
        }
        divisors.extend((1..=1024i64).map(|i| i.wrapping_mul(6364136223846793005) & i64::MAX));
        for &c in &divisors {
            let model = model(c);
            for a in dividends(c) {
                assert_eq!(model(BinOp::Div, a), a / c, "div {a} / {c}");
                assert_eq!(model(BinOp::Rem, a), a % c, "rem {a} % {c}");
            }
        }
    }

    #[test]
    fn model_reciprocal_covers_the_absolute_minimum() {
        for &c in &[3, 5, 7, 17, 23, 0x10001, (1 << 62) - 1, i64::MAX] {
            assert_eq!(model(c)(BinOp::Div, i64::MIN), i64::MIN / c);
            assert_eq!(model(c)(BinOp::Rem, i64::MIN), i64::MIN % c);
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

    #[test]
    fn let_bound_negative_divisor_truncates_toward_zero() {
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
