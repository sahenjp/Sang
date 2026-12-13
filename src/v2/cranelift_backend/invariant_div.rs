//! Strength reduction for a runtime divisor defined in the function entry
//! and reused by a loop. The entry computes one multiplier per SSA value.
//! The checked MIR still diagnoses zero and MIN/-1 at the original operation.

use crate::v2::mir::{BlockId, MirFunction, MirInst, ValueId};
use crate::v2::syntax::BinOp;
use cranelift_codegen::ir::{self, condcodes::IntCC, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use std::collections::{BTreeSet, HashSet};

fn is_cyclic(function: &MirFunction, start: BlockId) -> bool {
    let mut visited = vec![false; function.blocks.len()];
    let mut work = vec![start];
    while let Some(block) = work.pop() {
        if std::mem::replace(&mut visited[block], true) {
            continue;
        }
        if let Some(term) = &function.blocks[block].terminator {
            for next in term.successors() {
                if next == start {
                    return true;
                }
                work.push(next);
            }
        }
    }
    false
}

pub(super) fn entry_divisors(function: &MirFunction) -> BTreeSet<ValueId> {
    let entry = &function.blocks[0];
    let available: HashSet<_> = entry
        .params
        .iter()
        .copied()
        .chain(
            entry
                .instructions
                .iter()
                .filter(|inst| !matches!(inst, MirInst::Const { .. }))
                .filter_map(MirInst::destination),
        )
        .collect();
    let mut divisors = BTreeSet::new();
    for (id, block) in function.blocks.iter().enumerate().skip(1) {
        let mut candidates = block
            .instructions
            .iter()
            .filter_map(|inst| match inst {
                MirInst::Binary {
                    op: BinOp::Div | BinOp::Rem,
                    right,
                    ..
                } if available.contains(right) => Some(*right),
                _ => None,
            })
            .peekable();
        if candidates.peek().is_some() && is_cyclic(function, id) {
            divisors.extend(candidates);
        }
    }
    divisors
}

pub(super) struct Divisor {
    magnitude: ir::Value,
    multiplier: ir::Value,
    shift: ir::Value,
}

pub(super) fn prepare(builder: &mut FunctionBuilder<'_>, b: ir::Value) -> Divisor {
    // Setup can run even for a zero-trip loop with a zero divisor.
    let one = builder.ins().iconst(types::I64, 1);
    let abs = builder.ins().iabs(b);
    let magnitude = builder.ins().umax(abs, one);
    let below = builder.ins().isub(magnitude, one);
    let bits = builder.ins().bor(below, one);
    let zeros = builder.ins().clz(bits);
    let top = builder.ins().iconst(types::I64, 63);
    let shift = builder.ins().bxor(top, zeros);
    let multiplier = multiplier(builder, magnitude, shift);
    Divisor {
        magnitude,
        shift,
        multiplier,
    }
}

// Compute the low word of floor(2^(64+shift) / d) + 1. The high
// limb is 2^shift, below d except when d=1. Long division using word
// operations also works on targets without double-width division.
fn multiplier(builder: &mut FunctionBuilder<'_>, d: ir::Value, shift: ir::Value) -> ir::Value {
    let zero = builder.ins().iconst(types::I64, 0);
    let one = builder.ins().iconst(types::I64, 1);
    let high = builder.ins().ishl(one, shift);
    let unit = builder.ins().icmp_imm_u(IntCC::Equal, d, 1);
    let initial = builder.ins().select(unit, zero, high);
    let bits = builder.ins().iconst(types::I64, 64);
    let next = builder.create_block();
    let done = builder.create_block();
    let rem = builder.append_block_param(next, types::I64);
    let quotient = builder.append_block_param(next, types::I64);
    let remaining = builder.append_block_param(next, types::I64);
    builder
        .ins()
        .jump(next, &[initial.into(), zero.into(), bits.into()]);
    builder.switch_to_block(next);
    let twice = builder.ins().iadd(rem, rem); // rem < d <= 2^63
    let bit = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, twice, d);
    let sub = builder.ins().isub(twice, d);
    let rem = builder.ins().select(bit, sub, twice);
    let doubled = builder.ins().iadd(quotient, quotient);
    let low = builder.ins().uextend(types::I64, bit);
    let quotient = builder.ins().bor(doubled, low);
    let remaining = builder.ins().isub(remaining, one);
    let more = builder.ins().icmp_imm_u(IntCC::NotEqual, remaining, 0);
    builder.ins().brif(
        more,
        next,
        &[rem.into(), quotient.into(), remaining.into()],
        done,
        &[],
    );
    builder.switch_to_block(done);
    builder.ins().iadd(quotient, one)
}

pub(super) fn lower(
    builder: &mut FunctionBuilder<'_>,
    d: &Divisor,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
) -> ir::Value {
    // P = 2^(64+k), M = floor(P/d)+1. For d > 1, 2^k < d <= 2^(k+1),
    // so |a| * (M/P - 1/d) < 1/d except at MIN with a power-of-two
    // divisor (already an exact integer quotient there). The strict upward
    // bias makes truncation equal floor(a*M/P) plus one for negative a.
    // In signed representation M is always 2^64 + signed(multiplier),
    // including d=1 where M=2^64+1.
    let high = builder.ins().smulhi(a, d.multiplier);
    let product = builder.ins().iadd(high, a);
    let floor = builder.ins().sshr(product, d.shift);
    match op {
        BinOp::Div => {
            let sign = builder.ins().ushr_imm_u(a, 63);
            let quotient = builder.ins().iadd(floor, sign);
            let negative = builder.ins().icmp_imm_s(IntCC::SignedLessThan, b, 0);
            let neg = builder.ins().ineg(quotient);
            builder.ins().select(negative, neg, quotient)
        }
        _ => {
            // Apply the negative-dividend correction alongside the multiply.
            let sign = builder.ins().sshr_imm_u(a, 63);
            let correction = builder.ins().band(sign, d.magnitude);
            let biased = builder.ins().isub(a, correction);
            let multiple = builder.ins().imul(floor, d.magnitude);
            builder.ins().isub(biased, multiple)
        }
    }
}
