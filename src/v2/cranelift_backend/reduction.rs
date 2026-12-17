//! Process complete SIMD groups before the existing scalar worker loop. Only
//! compiler-generated workers with an inlined, straight-line integer map can
//! take this path. No call, trap or observable side effect may be skipped.
use super::{
    buffer_access, ir, types, BinOp, FunctionBuilder, InstBuilder, IntCC, MirFunction, MirInst,
    Terminator, Type, ValueId,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
enum Op {
    Input,
    Const(i64),
    Binary(BinOp, usize, usize),
    Shift(usize, u32),
}

struct Map {
    ops: Vec<Op>,
    output: usize,
    slice: bool,
    narrow: bool,
}

// Check the exact shell emitted by mir::parallel::worker and the inliner.
// If a later optimization changes that shell, keep the ordinary loop.
fn analyze(f: &MirFunction) -> Option<Map> {
    let slice = f.name.starts_with("$par_sum_by$");
    if !slice && !f.name.starts_with("$par_sum$") {
        return None;
    }
    let [entry, test, read, body @ .., update, done] = f.blocks.as_slice() else {
        return None;
    };
    let &[start, end, data] = entry.params.as_slice() else {
        return None;
    };
    let &[i, total] = test.params.as_slice() else {
        return None;
    };
    let &[value] = update.params.as_slice() else {
        return None;
    };
    let &[MirInst::Const {
        dst: zero,
        value: 0,
    }] = entry.instructions.as_slice()
    else {
        return None;
    };
    let &[MirInst::Binary {
        dst: cond,
        op: BinOp::Lt,
        left,
        right,
    }] = test.instructions.as_slice()
    else {
        return None;
    };
    let Some(Terminator::Branch {
        condition,
        then_target: 2,
        else_target,
        then_args,
        else_args,
    }) = &test.terminator
    else {
        return None;
    };
    let &[MirInst::Binary {
        dst: sum,
        op: BinOp::Add,
        left: acc,
        right: term,
    }, MirInst::Const { dst: one, value: 1 }, MirInst::Binary {
        dst: next,
        op: BinOp::Add,
        left: index,
        right: inc,
    }] = update.instructions.as_slice()
    else {
        return None;
    };
    let to_test = |term: &Option<Terminator>, args: [ValueId; 2]| matches!(term, Some(Terminator::Jump { target: 1, args: actual }) if actual == &args);
    if !to_test(&entry.terminator, [start, zero])
        || !to_test(&update.terminator, [next, sum])
        || (left, right, cond) != (i, end, *condition)
        || !then_args.is_empty()
        || !else_args.is_empty()
        || *else_target != f.blocks.len() - 1
        || !done.instructions.is_empty()
        || !matches!(done.terminator, Some(Terminator::Return { value }) if value == total)
        || (acc, term, index, inc) != (total, value, i, one)
        || body.is_empty()
    {
        return None;
    }
    let input = match (slice, read.instructions.as_slice()) {
        (false, []) => i,
        (true, [MirInst::BufferLoad { dst, buffer, index }]) if *buffer == data && *index == i => {
            *dst
        }
        _ => return None,
    };
    let mut values = HashMap::from([(input, 0usize)]);
    let mut locals = HashMap::new();
    let mut ops = vec![Op::Input];
    // A low word suffices for wrapping +, -, *, and bit operations. Right
    // shifts and the final widening sum need the *whole* unsigned word.
    // The range entry guard establishes this for the first input only.
    let mut fits = vec![!slice];
    for (offset, block) in std::iter::once(read).chain(body).enumerate() {
        if offset != 0 {
            for inst in &block.instructions {
                let (op, small) = match *inst {
                    MirInst::LocalSet { local, value } => {
                        locals.insert(local, *values.get(&value)?);
                        continue;
                    }
                    MirInst::LocalGet { dst, local } => {
                        values.insert(dst, *locals.get(&local)?);
                        continue;
                    }
                    MirInst::Const { value, .. } => {
                        (Op::Const(value), u32::try_from(value).is_ok())
                    }
                    MirInst::Binary {
                        op, left, right, ..
                    } => {
                        let a = *values.get(&left)?;
                        let b = *values.get(&right)?;
                        let binary = Op::Binary(op, a, b);
                        match op {
                            BinOp::Add | BinOp::Sub | BinOp::Mul => (binary, false),
                            BinOp::BitAnd => (binary, fits[a] || fits[b]),
                            BinOp::BitOr | BinOp::BitXor => (binary, fits[a] && fits[b]),
                            BinOp::Div if fits[a] => {
                                let Op::Const(d) = ops[b] else { return None };
                                let d = u32::try_from(d).ok()?;
                                if !d.is_power_of_two() {
                                    return None;
                                }
                                (Op::Shift(a, d.trailing_zeros()), true)
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                let dst = inst.destination()?;
                if f.values[dst] != Type::I64 || ops.len() >= 128 {
                    return None;
                }
                values.insert(dst, ops.len());
                ops.push(op);
                fits.push(small);
            }
        }
        let Some(Terminator::Jump { target, args }) = &block.terminator else {
            return None;
        };
        if *target != offset + 3 {
            return None;
        }
        for (&arg, &param) in args.iter().zip(&f.blocks[*target].params) {
            values.insert(param, *values.get(&arg)?);
        }
    }
    let output = *values.get(&value)?;
    let narrow = !slice && fits[output];
    if !narrow && ops.iter().any(|op| matches!(op, Op::Shift(..))) {
        return None;
    }
    Some(Map {
        ops,
        output,
        slice,
        narrow,
    })
}

fn splat(b: &mut FunctionBuilder<'_>, ty: ir::Type, x: i64) -> ir::Value {
    let scalar = if ty == types::I32X4 {
        b.ins().iconst(types::I32, x as i32 as i64)
    } else {
        b.ins().iconst(types::I64, x)
    };
    b.ins().splat(ty, scalar)
}

fn eval_step(
    b: &mut FunctionBuilder<'_>,
    map: &Map,
    consts: &[ir::Value],
    input: ir::Value,
) -> ir::Value {
    let mut results = consts.to_vec();
    results[0] = input;
    for (id, &op) in map.ops.iter().enumerate() {
        results[id] = match op {
            Op::Input | Op::Const(_) => continue,
            Op::Shift(x, bits) => {
                let shift = b.ins().iconst(types::I32, i64::from(bits));
                b.ins().ushr(results[x], shift)
            }
            Op::Binary(op, x, y) => {
                let (x, y) = (results[x], results[y]);
                match op {
                    BinOp::Add => b.ins().iadd(x, y),
                    BinOp::Sub => b.ins().isub(x, y),
                    BinOp::Mul => b.ins().imul(x, y),
                    BinOp::BitAnd => b.ins().band(x, y),
                    BinOp::BitOr => b.ins().bor(x, y),
                    BinOp::BitXor => b.ins().bxor(x, y),
                    _ => unreachable!(),
                }
            }
        };
    }
    let mut terms = results[map.output];
    if map.narrow {
        let lo = b.ins().uwiden_low(terms);
        let hi = b.ins().uwiden_high(terms);
        terms = b.ins().iadd(lo, hi);
    }
    terms
}

/// Rejoin the original loop with the first unprocessed index and partial sum.
/// This runs after the normal frame check. Workers contain no other calls on
/// the accepted path, and no scalar iteration can observe the grouping.
pub(super) fn prefix(
    b: &mut FunctionBuilder<'_>,
    f: &MirFunction,
    values: &HashMap<ValueId, ir::Value>,
) -> Option<[ir::BlockArg; 2]> {
    let map = analyze(f)?;
    let params = &f.blocks[0].params;
    let (start, end, data) = (values[&params[0]], values[&params[1]], values[&params[2]]);
    let (ty, width) = if map.narrow {
        (types::I32X4, 4i64)
    } else {
        (types::I64X2, 2)
    };
    let unroll_width = width * 2;
    let zero = b.ins().iconst(types::I64, 0);
    let init = b.create_block();
    let body2 = b.create_block();
    let after2 = b.create_block();
    let body1 = b.create_block();
    let finish = b.create_block();
    let tail = b.create_block();

    let at2 = b.append_block_param(body2, types::I64);
    let lanes2 = b.append_block_param(body2, ty);
    let acc0 = b.append_block_param(body2, types::I64X2);
    let acc1 = b.append_block_param(body2, types::I64X2);

    let at1 = b.append_block_param(body1, types::I64);
    let lanes1 = b.append_block_param(body1, ty);
    let acc_single = b.append_block_param(body1, types::I64X2);

    let done_at = b.append_block_param(finish, types::I64);
    let done_acc = b.append_block_param(finish, types::I64X2);

    let cursor = b.append_block_param(tail, types::I64);
    let subtotal = b.append_block_param(tail, types::I64);

    let positive = b.ins().icmp(IntCC::SignedLessThan, start, end);
    let count = b.ins().isub(end, start);
    let enough = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, count, width);
    let mut ok = b.ins().band(positive, enough);
    if map.narrow || map.slice {
        let nonnegative = b.ins().icmp(IntCC::SignedGreaterThanOrEqual, start, zero);
        // A slice worker is called only with a live, immutable allocation.
        let limit = if map.slice {
            buffer_access::length(b, data)
        } else {
            b.ins().iconst(types::I64, 1 << 32)
        };
        let within = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, limit);
        let valid = b.ins().band(nonnegative, within);
        ok = b.ins().band(ok, valid);
    }
    b.ins()
        .brif(ok, init, &[], tail, &[start.into(), zero.into()]);

    b.switch_to_block(init);
    // Hoist the payload pointer load out of the SIMD loop.
    let data_ptr = map.slice.then(|| buffer_access::data_ptr(b, data));
    let empty = splat(b, types::I64X2, 0);
    let first = if map.slice {
        empty
    } else {
        let base = if map.narrow {
            b.ins().ireduce(types::I32, start)
        } else {
            start
        };
        let base = b.ins().splat(ty, base);
        let mut offsets = splat(b, ty, 0);
        for lane in 1..width {
            let offset = b.ins().iconst(ty.lane_type(), lane);
            offsets = b.ins().insertlane(offsets, offset, lane as u8);
        }
        b.ins().iadd(base, offsets)
    };
    let stride = splat(b, ty, width);
    let stride2 = splat(b, ty, unroll_width);
    let mut consts = vec![first; map.ops.len()];
    for (id, &op) in map.ops.iter().enumerate() {
        if let Op::Const(n) = op {
            consts[id] = splat(b, ty, n);
        }
    }
    let enough2 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, count, unroll_width);
    b.ins().brif(
        enough2,
        body2,
        &[start.into(), first.into(), empty.into(), empty.into()],
        body1,
        &[start.into(), first.into(), empty.into()],
    );

    b.switch_to_block(body2);
    let in0 = if let Some(ptr) = data_ptr {
        buffer_access::load_pair_from_ptr(b, ptr, at2)
    } else {
        lanes2
    };
    let terms0 = eval_step(b, &map, &consts, in0);
    let sum0 = b.ins().iadd(acc0, terms0);

    let step1_at = b.ins().iadd_imm_s(at2, width);
    let in1 = if let Some(ptr) = data_ptr {
        buffer_access::load_pair_from_ptr(b, ptr, step1_at)
    } else {
        b.ins().iadd(lanes2, stride)
    };
    let terms1 = eval_step(b, &map, &consts, in1);
    let sum1 = b.ins().iadd(acc1, terms1);

    let next2 = b.ins().iadd_imm_s(at2, unroll_width);
    let next_lanes2 = if map.slice {
        lanes2
    } else {
        b.ins().iadd(lanes2, stride2)
    };
    let remaining2 = b.ins().isub(end, next2);
    let more2 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, remaining2, unroll_width);
    b.ins().brif(
        more2,
        body2,
        &[next2.into(), next_lanes2.into(), sum0.into(), sum1.into()],
        after2,
        &[],
    );

    b.switch_to_block(after2);
    let combined = b.ins().iadd(sum0, sum1);
    let more1 = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, remaining2, width);
    b.ins().brif(
        more1,
        body1,
        &[next2.into(), next_lanes2.into(), combined.into()],
        finish,
        &[next2.into(), combined.into()],
    );

    b.switch_to_block(body1);
    let in_single = if let Some(ptr) = data_ptr {
        buffer_access::load_pair_from_ptr(b, ptr, at1)
    } else {
        lanes1
    };
    let terms_single = eval_step(b, &map, &consts, in_single);
    let sum_single = b.ins().iadd(acc_single, terms_single);
    let next1 = b.ins().iadd_imm_s(at1, width);
    b.ins().jump(finish, &[next1.into(), sum_single.into()]);

    b.switch_to_block(finish);
    let a = b.ins().extractlane(done_acc, 0);
    let c = b.ins().extractlane(done_acc, 1);
    let total = b.ins().iadd(a, c);
    b.ins().jump(tail, &[done_at.into(), total.into()]);

    b.switch_to_block(tail);
    Some([cursor.into(), subtotal.into()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::cli::analyze as compile;

    fn shape(source: &str) -> Option<(bool, bool)> {
        let program = compile(source).unwrap().mir;
        program
            .functions
            .iter()
            .find_map(analyze)
            .map(|map| (map.slice, map.narrow))
    }

    #[test]
    fn select_only_integer_maps_with_a_proven_lane_width() {
        let program =
            |expr: &str| format!("fn main() i64 {{ par_sum(0, arg(0), 2, |x i64| {expr}) }}");
        for expr in [
            "x",
            "x / 128",
            "bit_and(x * 39 + 11, 4294967295)",
            "bit_or(x, 8)",
        ] {
            assert_eq!(shape(&program(expr)), Some((false, true)), "{expr}");
        }
        assert_eq!(
            shape(include_str!("../../../bench/parallel/scramble.sg")),
            Some((false, true))
        );
        for expr in ["x * x", "x - 1", "bit_or(x, 4294967296)"] {
            assert_eq!(shape(&program(expr)), Some((false, false)), "{expr}");
        }
        assert_eq!(
            shape("fn main() i64 { let a = buffer(77, 2); par_sum_by(a, 2, |x i64| x * x) }"),
            Some((true, false))
        );
        for expr in [
            "x / 3",
            "x % 9",
            "x / (x - 1)",
            "bit_and((x - 1) / 8, 15)",
            "if x == 0 { 8 } else { x }",
        ] {
            assert_eq!(shape(&program(expr)), None, "{expr}");
        }
    }
}
