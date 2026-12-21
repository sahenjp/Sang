//! Conservative bounds for verified MIR. Each fact describes every execution
//! of an instruction, including all loop iterations. No branch is assumed dead.
use super::{BinOp, MirFunction, MirInst, Terminator, Type, ValueId};
use std::collections::HashMap;

use crate::v2::mir::cfg::{compute_cfg, compute_dominators, dominates, MAX_BLOCKS};
use crate::v2::mir::{loops, MirBlock};

// Some(n) represents [0, n]. None includes every signed i64.
type Bound = Option<i64>;

#[derive(Default)]
pub(super) struct Ranges {
    upper: Vec<Bound>,
    lengths: Vec<Option<i64>>,
    guarded: std::collections::HashSet<(ValueId, ValueId)>,
    non_null: Vec<bool>,
    fixed_storage: Vec<bool>,
}

impl Ranges {
    pub(super) fn analyze(f: &MirFunction, constants: &HashMap<ValueId, i64>) -> Self {
        let instructions = || f.blocks.iter().flat_map(|b| &b.instructions);
        if f.debug.is_some()
            || !instructions().any(|inst| {
                matches!(
                    inst,
                    MirInst::BufferLoad { .. }
                        | MirInst::BufferStore { .. }
                        | MirInst::Binary {
                            op: BinOp::Div | BinOp::Rem,
                            ..
                        }
                )
            })
        {
            return Self::default();
        }
        // A verified owned buffer is live at each access. Only propagate
        // lengths from direct allocations and singly assigned owner locals.
        // An exact loop guard can separately prove a dynamic length.
        let mut limits = loops::limits(f, constants);
        let mut lengths = vec![None; f.values.len()];
        let mut allocation_size = HashMap::new();
        let mut measured = HashMap::new();
        let mut owners = vec![None; f.locals.len()];
        let mut assigned = vec![false; f.locals.len()];
        for inst in instructions() {
            match *inst {
                MirInst::BufferAlloc { dst, len, .. } => {
                    allocation_size.insert(dst, len);
                    lengths[dst] = constants.get(&len).copied().filter(|&n| n > 0);
                }
                MirInst::BufferLen { dst, buffer } => {
                    measured.insert(dst, buffer);
                }
                MirInst::LocalSet { local, value } if f.locals[local].is_buffer() => {
                    owners[local] = (!assigned[local]).then_some(value);
                    assigned[local] = true;
                }
                _ => {}
            }
        }
        let mut roots = HashMap::new();
        for inst in instructions() {
            if let MirInst::LocalGet { local, dst } = *inst {
                if let Some(root) = owners[local].filter(|v| allocation_size.contains_key(v)) {
                    lengths[dst] = lengths[root];
                    roots.insert(dst, root);
                }
            }
        }
        // Match the very same SSA length or len of the same live buffer.
        // Reassigned slices deliberately retain distinct identities.
        let root = |v: ValueId| roots.get(&v).copied().unwrap_or(v);
        // A push preserves all previous valid indices. A pop or clear can
        // invalidate a length captured before the call, including inside the
        // RHS of an indexed assignment. Fail closed on an unknown owner.
        // Any push, pop, or clear can reallocate or change the buffer's
        // storage/length, so track them separately for fixed_storage.
        let mut shrunk = std::collections::HashSet::new();
        let mut mutated = std::collections::HashSet::new();
        for inst in instructions() {
            if let MirInst::Call { function, args, .. } = inst {
                match function.as_str() {
                    "pop" | "clear" | "pop.u8" | "clear.u8" => {
                        let owner = root(args[0]);
                        if !allocation_size.contains_key(&owner) {
                            return Self::default();
                        }
                        shrunk.insert(owner);
                        mutated.insert(owner);
                    }
                    "push" | "push.u8" => {
                        let owner = root(args[0]);
                        mutated.insert(owner);
                    }
                    _ => {}
                }
            }
        }
        let mut non_null = vec![false; f.values.len()];
        let mut fixed_storage = vec![false; f.values.len()];
        for id in 0..f.values.len() {
            let owner = root(id);
            if allocation_size.contains_key(&owner) {
                non_null[id] = true;
                if !mutated.contains(&owner) {
                    fixed_storage[id] = true;
                }
            }
        }
        if !shrunk.is_empty() {
            for (id, length) in lengths.iter_mut().enumerate() {
                if shrunk.contains(&root(id)) {
                    *length = None;
                }
            }
        }
        let mut upper = vec![None; f.values.len()];
        let mut converged = false;
        // Iterate range propagation and sub-range loop discovery so outer
        // non-negative induction variables can prove inner `for j in i..end` loops.
        for _ in 0..4 {
            upper.fill(None);
            let mut locals = vec![Some(0); f.locals.len()];
            // Start inferred values at zero, keeping all external inputs and
            // unmodelled instructions unknown. A candidate becomes a proof only
            // after every definition, local write and incoming edge fits it.
            for block in f.blocks.iter().skip(1) {
                for &param in &block.params {
                    if f.values[param] == Type::I64 {
                        upper[param] = Some(0);
                    }
                }
            }
            for inst in instructions() {
                match *inst {
                    MirInst::Const { dst, value } if value >= 0 => upper[dst] = Some(value),
                    MirInst::BufferLen { dst, buffer } => {
                        upper[dst] = Some(lengths[buffer].unwrap_or(i64::MAX));
                    }
                    MirInst::Call {
                        dst, ref function, ..
                    } if function == "str_len" => {
                        upper[dst] = Some(i64::MAX);
                    }
                    MirInst::Binary { dst, .. } | MirInst::LocalGet { dst, .. }
                        if f.values[dst] == Type::I64 =>
                    {
                        upper[dst] = Some(0)
                    }
                    _ => {}
                }
            }
            // Widen growing counters to unknown and bound compiler work. If a
            // long dependency chain still changes, discard all tentative facts.
            converged = false;
            for round in 0..16 {
                let mut changed = false;
                let mut join = |slot: &mut Bound, incoming: Bound| {
                    let Some(old) = *slot else { return };
                    if incoming.is_some_and(|n| n <= old) {
                        return;
                    }
                    *slot = if round < 8 { incoming } else { None };
                    changed = true;
                };
                for block in &f.blocks {
                    for inst in &block.instructions {
                        match *inst {
                            MirInst::LocalSet { local, value } => {
                                join(&mut locals[local], upper[value])
                            }
                            MirInst::LocalGet { local, dst } => {
                                let bound = match limits.get(&dst) {
                                    Some(end) => Some(
                                        constants
                                            .get(end)
                                            .copied()
                                            .unwrap_or(i64::MAX)
                                            .saturating_sub(1)
                                            .max(0),
                                    ),
                                    None => locals[local],
                                };
                                join(&mut upper[dst], bound);
                            }
                            MirInst::Binary {
                                dst,
                                op,
                                left,
                                right,
                            } if upper[dst].is_some() => {
                                let limit = binary(
                                    op,
                                    upper[left],
                                    upper[right],
                                    constants.get(&right).copied(),
                                );
                                join(&mut upper[dst], limit);
                            }
                            _ => {}
                        }
                    }
                    if let Some(term) = &block.terminator {
                        for (target, args) in term.edges() {
                            for (&param, &arg) in f.blocks[target].params.iter().zip(args) {
                                let incoming = upper[arg];
                                join(&mut upper[param], incoming);
                            }
                        }
                    }
                }
                if !changed {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Self::default();
            }
            let prev_len = limits.len();
            extend_subrange_limits(f, &upper, &mut limits);
            if limits.len() == prev_len {
                break;
            }
        }
        if !converged {
            return Self::default();
        }

        let min_bounds = collect_min_bounds(f);
        let mut guarded = std::collections::HashSet::new();
        for inst in instructions() {
            if let MirInst::BufferLoad { buffer, index, .. }
            | MirInst::BufferStore { buffer, index, .. } = *inst
            {
                let Some(&end) = limits.get(&index) else {
                    continue;
                };
                let buf_root = root(buffer);
                if shrunk.contains(&buf_root) {
                    continue;
                }
                if bounded_by_buffer(
                    end,
                    buf_root,
                    &allocation_size,
                    &measured,
                    &root,
                    &min_bounds,
                ) {
                    guarded.insert((buffer, index));
                }
            }
        }
        Self {
            upper,
            lengths,
            guarded,
            non_null,
            fixed_storage,
        }
    }

    pub(super) fn nonnegative(&self, value: ValueId) -> bool {
        self.upper.get(value).is_some_and(Option::is_some)
    }

    pub(super) fn in_bounds(&self, buffer: ValueId, index: ValueId) -> bool {
        self.guarded.contains(&(buffer, index))
            || matches!((self.upper.get(index), self.lengths.get(buffer)), (Some(Some(max)), Some(Some(len))) if max < len)
    }

    pub(super) fn non_null(&self, buffer: ValueId) -> bool {
        self.non_null.get(buffer).copied().unwrap_or(false)
    }

    pub(super) fn fixed_storage(&self, buffer: ValueId) -> bool {
        self.fixed_storage.get(buffer).copied().unwrap_or(false)
    }
}

fn binary(op: BinOp, a: Bound, b: Bound, divisor: Option<i64>) -> Bound {
    match op {
        BinOp::Add => a?.checked_add(b?),
        BinOp::Mul => a?.checked_mul(b?),
        // A nonnegative mask clears the sign bit, even on an unknown input.
        BinOp::BitAnd => match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            _ => a.or(b),
        },
        BinOp::Rem => Some(a?.min(divisor.filter(|&d| d > 0)? - 1)),
        BinOp::Div => Some(a? / divisor.filter(|&d| d > 0)?),
        _ => None,
    }
}

fn loop_header(block: &MirBlock) -> Option<(usize, usize, ValueId)> {
    let [MirInst::LocalGet { dst: read, local }, MirInst::Binary {
        dst,
        op: BinOp::Lt,
        left,
        right,
    }] = block.instructions.as_slice()
    else {
        return None;
    };
    let Terminator::Branch {
        condition,
        then_target,
        else_target,
        ..
    } = block.terminator.as_ref()?
    else {
        return None;
    };
    (block.params.is_empty() && read == left && dst == condition && then_target != else_target)
        .then_some((*local, *then_target, *right))
}

fn loop_increments(block: &MirBlock, index: usize) -> bool {
    matches!(
        block.instructions.as_slice(),
        [
            ..,
            MirInst::LocalGet { local, dst: old },
            MirInst::Const { dst: one, value: 1 },
            MirInst::Binary {
                dst: next,
                op: BinOp::Add,
                left,
                right
            },
            MirInst::LocalSet { local: store, value }
        ] if *local == index && *store == index && left == old && right == one && value == next
    )
}

/// Extends `limits` with counted loops whose initial value is proven
/// non-negative (`upper[start].is_some()`), e.g. `for j in i..end`.
fn extend_subrange_limits(
    f: &MirFunction,
    upper: &[Bound],
    limits: &mut HashMap<ValueId, ValueId>,
) {
    if f.blocks.len() > MAX_BLOCKS || !f.blocks.iter().any(|b| loop_header(b).is_some()) {
        return;
    }
    let mut writes = vec![0usize; f.locals.len()];
    for inst in f.blocks.iter().flat_map(|b| &b.instructions) {
        if let MirInst::LocalSet { local, .. } = *inst {
            writes[local] += 1;
        }
    }
    let (reachable, preds, order) = compute_cfg(f);
    let doms = compute_dominators(&reachable, &preds, &order);
    let mut guards = HashMap::new();
    for (id, block) in f.blocks.iter().enumerate().skip(1) {
        let Some((index, body, end)) = loop_header(block) else {
            continue;
        };
        if f.locals[index] != Type::I64 || writes[index] != 2 || body == 0 || preds[body] != [id] {
            continue;
        }
        let &[a, b] = preds[id].as_slice() else {
            continue;
        };
        let (entry, back) = if dominates(&doms, body, a) {
            (b, a)
        } else {
            (a, b)
        };
        if !dominates(&doms, body, back)
            || dominates(&doms, body, entry)
            || ![entry, back].iter().all(|&p| {
                matches!(f.blocks[p].terminator, Some(Terminator::Jump { target, .. }) if target == id)
            })
        {
            continue;
        }
        let Some(&MirInst::LocalSet { local, value }) = f.blocks[entry].instructions.last() else {
            continue;
        };
        if local == index
            && upper.get(value).is_some_and(Option::is_some)
            && loop_increments(&f.blocks[back], index)
        {
            guards.insert(index, (body, end));
        }
    }
    for (id, block) in f.blocks.iter().enumerate() {
        for inst in &block.instructions {
            if let MirInst::LocalGet { dst, local } = *inst {
                if let Some(&(body, end)) = guards.get(&local) {
                    if dominates(&doms, body, id) {
                        limits.entry(dst).or_insert(end);
                    }
                }
            }
        }
    }
}

/// Collects `dst <= bound` relationships from `min(a, b)` diamond patterns
/// such as `if a < b { a } else { b }`.
fn collect_min_bounds(f: &MirFunction) -> HashMap<ValueId, Vec<ValueId>> {
    let mut result: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut pred_count = vec![0usize; f.blocks.len()];
    if !pred_count.is_empty() {
        pred_count[0] = 1;
    }
    for block in &f.blocks {
        if let Some(term) = &block.terminator {
            for (target, _) in term.edges() {
                if target < pred_count.len() {
                    pred_count[target] += 1;
                }
            }
        }
    }
    let mut cmp_defs: HashMap<ValueId, (BinOp, ValueId, ValueId)> = HashMap::new();
    for block in &f.blocks {
        for inst in &block.instructions {
            if let MirInst::Binary {
                dst,
                op: op @ (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge),
                left,
                right,
            } = *inst
            {
                if f.values[left] == Type::I64 {
                    cmp_defs.insert(dst, (op, left, right));
                }
            }
        }
    }
    for block in &f.blocks {
        let Some(Terminator::Branch {
            condition,
            then_target,
            then_args,
            else_target,
            else_args,
        }) = &block.terminator
        else {
            continue;
        };
        if !then_args.is_empty() || !else_args.is_empty() || then_target == else_target {
            continue;
        }
        let Some(&(op, left, right)) = cmp_defs.get(condition) else {
            continue;
        };
        let (then_block, else_block) = (&f.blocks[*then_target], &f.blocks[*else_target]);
        if pred_count[*then_target] != 1
            || pred_count[*else_target] != 1
            || !then_block.params.is_empty()
            || !else_block.params.is_empty()
        {
            continue;
        }
        let (
            Some(Terminator::Jump {
                target: t_merge,
                args: t_args,
            }),
            Some(Terminator::Jump {
                target: e_merge,
                args: e_args,
            }),
        ) = (&then_block.terminator, &else_block.terminator)
        else {
            continue;
        };
        if t_merge != e_merge
            || pred_count[*t_merge] != 2
            || t_args.len() != 1
            || e_args.len() != 1
            || f.blocks[*t_merge].params.len() != 1
        {
            continue;
        }
        let (t_arg, e_arg) = (t_args[0], e_args[0]);
        let is_min = match op {
            BinOp::Lt | BinOp::Le => t_arg == left && e_arg == right,
            BinOp::Gt | BinOp::Ge => t_arg == right && e_arg == left,
            _ => false,
        };
        if is_min {
            let dst = f.blocks[*t_merge].params[0];
            result.entry(dst).or_default().extend([left, right]);
        }
    }
    result
}

fn bounded_by_buffer(
    end: ValueId,
    buf_root: ValueId,
    allocation_size: &HashMap<ValueId, ValueId>,
    measured: &HashMap<ValueId, ValueId>,
    root: &impl Fn(ValueId) -> ValueId,
    min_bounds: &HashMap<ValueId, Vec<ValueId>>,
) -> bool {
    let mut stack = vec![(end, 0u8)];
    while let Some((val, depth)) = stack.pop() {
        if allocation_size.get(&buf_root) == Some(&val)
            || measured.get(&val).is_some_and(|&b| root(b) == buf_root)
        {
            return true;
        }
        if depth < 4 {
            if let Some(parents) = min_bounds.get(&val) {
                for &p in parents {
                    stack.push((p, depth + 1));
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::{cli::analyze, cranelift_backend::numeric::constant_values};

    fn accesses_of(source: &str, name: &str) -> Vec<bool> {
        let program = analyze(source).unwrap().mir;
        let main = program.functions.iter().find(|f| f.name == name).unwrap();
        let facts = Ranges::analyze(main, &constant_values(main));
        main.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| match *inst {
                MirInst::BufferLoad { buffer, index, .. }
                | MirInst::BufferStore { buffer, index, .. } => {
                    Some(facts.in_bounds(buffer, index))
                }
                _ => None,
            })
            .collect()
    }

    fn accesses(source: &str) -> Vec<bool> {
        accesses_of(source, "main")
    }

    #[test]
    fn counted_loops_match_allocation_or_length_of_same_owner() {
        let source = "fn main() i64 {
            let n = arg(0)
            mut b = buffer(n, 7)
            for i in 1..n {
                if i > 2 { b[i] = b[i] + 1 }
            }
            len(b)
        }";
        for end in ["n", "len(b)"] {
            assert_eq!(
                accesses(&source.replace("1..n", &format!("1..{end}"))),
                [true, true]
            );
        }
        for variant in [
            source.replace("1..n", "-1..n"),
            source.replace("1..n", "1..arg(1)"),
            source.replace("1..n", "1..(n + 1)"),
            source.replace("b[i]", "b[i + 1]"),
            source
                .replace("let n", "mut n")
                .replace("for i", "n += 1; for i"),
            source.replace("for i in 1..n {", "mut i = 0; while i < n { i += 1;"),
        ] {
            assert_eq!(accesses(&variant), [false, false], "{variant}");
        }
    }

    #[test]
    fn nested_derived_lengths_are_scoped_to_their_own_iterations() {
        let source = "fn main() i64 {
            let n = arg(0)
            mut a = buffer(n, 0)
            for i in 0..n {
                let count = i + 1
                let b = buffer(count, 1)
                for j in 0..count { a[i] += b[j] }
            }
            len(a)
        }";
        assert_eq!(accesses(source), [true, true, true]);
        assert_eq!(
            accesses(&source.replace("0..count", "0..n")),
            [true, false, true]
        );
    }

    #[test]
    fn slice_proofs_require_the_exact_measured_value() {
        let source = "fn sum(a, b [i64]) i64 {
            mut s = 0
            for i in 0..len(a) { s += a[i] + b[i] }
            s
        }
        fn main() i64 { let x = buffer(arg(0), 0); sum(x, x) }";
        assert_eq!(accesses_of(source, "sum"), [true, false]);
        let variant = source
            .replace("for i", "mut view = a; for i")
            .replace("len(a) { s += a[i]", "len(view) { view = b; s += view[i]");
        assert_eq!(accesses_of(&variant, "sum"), [false, false]);
    }

    #[test]
    fn bounded_recurrence_proves_both_accesses() {
        let source = "fn main() i64 {
            mut bins = buffer(64, 0)
            mut state = 1
            for i in 0..arg(0) {
                state = state * 101 % 997
                let index = state % 64
                bins[index] = bins[index] + 1
            }
            0
        }";
        assert_eq!(accesses(source), [true, true]);
        for variant in [
            source.replace("buffer(64", "buffer(63"),
            source.replace("buffer(64", "buffer(arg(1)"),
            source.replace("state = 1", "state = arg(1)"),
            source.replace("101", "9223372036854775807"),
            source.replace("state % 64", "i"),
        ] {
            assert_eq!(accesses(&variant), [false, false], "{variant}");
        }
    }

    #[test]
    fn every_predecessor_must_fit_the_allocation() {
        let source = "fn main() i64 {
            let b = buffer(8, 1)
            let i = if arg(0) == 0 { 4 } else { bit_and(arg(1), 7) }
            b[i]
        }";
        assert_eq!(accesses(source), [true]);
        for value in ["8", "-1", "arg(2)"] {
            assert_eq!(
                accesses(&source.replace("{ 4 }", &format!("{{ {value} }}"))),
                [false]
            );
        }
    }
}
