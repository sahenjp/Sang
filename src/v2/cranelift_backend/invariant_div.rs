//! Strength reduction for a runtime divisor that is invariant inside a loop
//! and reused by one of its divisions. The block that defines the divisor
//! computes one multiplier per SSA value, ahead of the loop.
//! The checked MIR still diagnoses zero and MIN/-1 at the original operation.

use crate::v2::hir::Type;
use crate::v2::mir::{BlockId, MirFunction, MirInst, Terminator, ValueId};
use crate::v2::syntax::BinOp;
use cranelift_codegen::ir::{self, condcodes::IntCC, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use std::collections::{BTreeMap, HashMap, HashSet};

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

/// One edge of the CFG: a target block and the arguments it receives.
fn edges(terminator: &Terminator) -> Vec<(BlockId, &[ValueId])> {
    match terminator {
        Terminator::Jump { target, args } => vec![(*target, args)],
        Terminator::Branch {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![(*then_target, then_args), (*else_target, else_args)],
        Terminator::Return { .. } | Terminator::RuntimeError { .. } | Terminator::Propagate => {
            Vec::new()
        }
    }
}

/// Maps every block parameter that all predecessors feed with the same value
/// to that value, so a loop-carried operand written as a block parameter is
/// recognized as the preheader value it forwards.
fn uniform_params(function: &MirFunction) -> HashMap<ValueId, ValueId> {
    // A parameter is uniformly fed only while every predecessor edge agrees;
    // once two edges disagree the agreement can never come back, even if a
    // later edge repeats the first value.
    enum Uniform {
        Unknown,
        Same(ValueId),
        Mixed,
    }
    let mut forward: HashMap<ValueId, ValueId> = HashMap::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for (position, &param) in block.params.iter().enumerate() {
            let mut common = Uniform::Unknown;
            let mut fed = false;
            for other in &function.blocks {
                if let Some(terminator) = &other.terminator {
                    for (target, args) in edges(terminator) {
                        if target != index {
                            continue;
                        }
                        fed = true;
                        match args.get(position).copied() {
                            Some(arg) => match common {
                                Uniform::Unknown => common = Uniform::Same(arg),
                                Uniform::Same(value) if value == arg => {}
                                _ => common = Uniform::Mixed,
                            },
                            None => common = Uniform::Mixed,
                        }
                    }
                }
            }
            if fed {
                if let Uniform::Same(value) = common {
                    if value != param {
                        forward.insert(param, value);
                    }
                }
            }
        }
    }
    // Resolve chains of forwarded parameters to the value they carry.
    let mut resolved = forward.clone();
    loop {
        let mut changed = false;
        for (param, value) in &forward {
            let mut target = *value;
            let mut steps = 0;
            while let Some(&next) = forward.get(&target) {
                if next == target || steps > forward.len() {
                    break;
                }
                target = next;
                steps += 1;
            }
            if resolved.get(param) != Some(&target) {
                resolved.insert(*param, target);
                changed = true;
            }
        }
        if !changed {
            return resolved;
        }
    }
}

/// Where one recognized divisor is prepared: the block that defines the
/// value it forwards, and the value itself.
pub(super) struct DivisorSite {
    pub(super) block: BlockId,
    pub(super) value: ValueId,
}

/// Every division or remainder inside a loop whose divisor is invariant there:
/// defined outside every loop, or forwarded unchanged through block
/// parameters. The map is keyed by the operand id the operation uses.
pub(super) fn entry_divisors(function: &MirFunction) -> BTreeMap<ValueId, DivisorSite> {
    let cyclic: Vec<bool> = (0..function.blocks.len())
        .map(|id| is_cyclic(function, id))
        .collect();
    // Definition block of every value; entry parameters count as defined by
    // the entry block.
    let mut definition: HashMap<ValueId, BlockId> = HashMap::new();
    if let Some(entry) = function.blocks.first() {
        for &param in &entry.params {
            definition.insert(param, 0);
        }
    }
    for (id, block) in function.blocks.iter().enumerate() {
        for inst in &block.instructions {
            if let Some(dst) = inst.destination() {
                definition.insert(dst, id);
            }
        }
    }
    let forwarded = uniform_params(function);
    let resolve = |value: ValueId| forwarded.get(&value).copied().unwrap_or(value);
    // Values a loop cannot redefine: literals stay on the constant-divisor
    // path, so only non-`Const` definitions outside every loop qualify, plus
    // the entry parameters, which are function inputs.
    let mut literals = HashSet::new();
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::Const { dst, .. } = inst {
                literals.insert(*dst);
            }
        }
    }
    let mut invariant: HashMap<ValueId, BlockId> = HashMap::new();
    if let Some(entry) = function.blocks.first() {
        for &param in &entry.params {
            invariant.insert(param, 0);
        }
    }
    for (value, &block) in &definition {
        if !cyclic[block] && !literals.contains(value) {
            invariant.insert(*value, block);
        }
    }
    let mut divisors = BTreeMap::new();
    for (id, block) in function.blocks.iter().enumerate().skip(1) {
        if !cyclic[id] {
            continue;
        }
        for inst in &block.instructions {
            if let MirInst::Binary {
                op: BinOp::Div | BinOp::Rem,
                right,
                ..
            } = inst
            {
                if function.values[*right] != Type::I64 {
                    continue;
                }
                let value = resolve(*right);
                if let Some(&def) = invariant.get(&value) {
                    divisors.insert(*right, DivisorSite { block: def, value });
                }
            }
        }
    }
    divisors
}

#[derive(Clone)]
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
