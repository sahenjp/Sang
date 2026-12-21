//! MIR optimization passes.
//!
//! Every rewrite runs on MIR that already passed [`super::validate`], and the
//! result must pass it again: `build` re-runs the complete verifier, including
//! the ownership analysis in `ownership`, after these passes. The passes are:
//!
//! 1. inlining of small, non-recursive, scalar-only functions,
//! 2. inlining of small effectful helpers whose `perform` sites then land
//!    inside the caller's handler bodies,
//! 3. constant folding and algebraic identities,
//! 4. constant branch elimination and unreachable block removal,
//! 5. dead instruction elimination,
//! 6. SSA value compaction,
//! 7. static resolution of `perform` sites to their handler arms, in
//!    `handlers`, which also inlines arms that can only `resume`,
//! 8. elision of handler frames that no dynamic dispatch can reach, in
//!    `handlers`, which keeps stateful captures in plain locals,
//! 9. bounded expansion of short counted loops and guarded composition
//!    of modular affine recurrences.
//!
//! Values are SSA ids indexed into `MirFunction::values`, so dropping a
//! definition also renumbers every use. `compact_values` performs that
//! renumbering, which is what keeps the "defined exactly once" invariant that
//! `validate` checks.

use super::{BlockId, MirBlock, MirFunction, MirInst, MirProgram, Terminator, ValueId};
use crate::v2::hir::Type;
use crate::v2::syntax::{BinOp, UnaryOp};
use std::collections::{HashMap, HashSet, VecDeque};

mod handlers;
mod modular;
mod unroll;
mod unswitch;

/// Largest callee body, in MIR instructions, that is inlined at a call site.
const INLINE_INSTRUCTION_LIMIT: usize = 20;

/// The callback is the hot loop of one generated worker per operation.
/// Allow larger numeric maps there without growing ordinary call sites.
const WORKER_INLINE_LIMIT: usize = 48;

/// Largest effectful helper body, in MIR instructions, that is inlined at a
/// call site. One `perform` site costs about thirteen MIR instructions and
/// every checked division or remainder about ten more, so a helper that is
/// small in source still expands past the pure limit. Inlining such a helper
/// removes its dynamic dispatches outright, which is worth more than the code
/// growth that the shared per-caller budget below already bounds.
const EFFECTFUL_INLINE_INSTRUCTION_LIMIT: usize = 48;

/// Total inlined instructions allowed per caller, which bounds code growth.
const INLINE_BUDGET: usize = 120;

/// Bound on inlining rounds. The call graph is acyclic for every callee that is
/// eligible, so each round removes one level of the chain.
const INLINE_ROUNDS: usize = 4;

/// Bound on folding rounds; each round can expose new unreachable blocks.
const SIMPLIFY_ROUNDS: usize = 3;

/// A single-instruction rewrite that keeps the destination value.
enum Rewrite {
    Constant(i64),
    Float(f64),
    Alias(ValueId),
}

/// Runs every optimization pass over the whole program.
pub(super) fn optimize(program: &mut MirProgram) {
    let recursive = recursive_functions(program);
    let candidates = inline_candidates(program, &recursive);
    if !candidates.is_empty() {
        for function in &mut program.functions {
            // A recursive caller spends the call-stack budget on its own depth,
            // so growing its frame through inlining would change how deep the
            // same program may recurse.
            if recursive.contains(&function.name) {
                continue;
            }
            inline_calls(function, &candidates);
        }
    }
    // Effectful helpers must be inlined before performs are resolved, because
    // only a `perform` inside its handler's body can see the frame statically.
    let abort_capable = handlers::abort_capable_set(program);
    let effectful = handlers::effectful_inline_candidates(program, &recursive);
    if !effectful.is_empty() {
        for function in &mut program.functions {
            if recursive.contains(&function.name) {
                continue;
            }
            handlers::inline_effectful_calls(function, &effectful, &abort_capable);
        }
    }
    for function in &mut program.functions {
        simplify(function);
    }
    let context = handlers::context(program, &abort_capable);
    for function in &mut program.functions {
        handlers::rewrite_performs(function, &context);
    }
    for function in &mut program.functions {
        simplify(function);
    }
    // A handler frame can only leave the runtime handler stack once nothing
    // reachable can dispatch its effect dynamically any more, so this pass
    // needs the final dispatch landscape the rewrites above produced.
    let dynamic = handlers::dynamic_effect_sets(program, &context);
    for function in &mut program.functions {
        handlers::elide_frames(function, &dynamic);
        if !recursive.contains(&function.name) {
            unroll::small_loops(function);
        }
        unswitch::unswitch_loops(function);
    }
    for function in &mut program.functions {
        simplify(function);
    }
}

fn is_scalar(ty: Type) -> bool {
    matches!(ty, Type::I64 | Type::F64 | Type::Bool | Type::Unit)
}

fn is_effect_inst(inst: &MirInst) -> bool {
    matches!(
        inst,
        MirInst::EffectFind { .. }
            | MirInst::EffectPending { .. }
            | MirInst::EffectAbort { .. }
            | MirInst::EffectTake { .. }
            | MirInst::EffectDispatch { .. }
            | MirInst::HandlerEnter { .. }
            | MirInst::HandlerExit { .. }
            | MirInst::FrameLoad { .. }
            | MirInst::FrameStore { .. }
    )
}

fn instruction_count(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .map(|block| block.instructions.len())
        .sum()
}

/// Every function that reaches itself through the call graph.
pub(super) fn recursive_functions(program: &MirProgram) -> HashSet<String> {
    let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
    for function in &program.functions {
        let mut callees = Vec::new();
        for block in &function.blocks {
            for inst in &block.instructions {
                if let MirInst::Call {
                    function: callee, ..
                } = inst
                {
                    callees.push(callee.as_str());
                }
            }
        }
        edges.insert(function.name.as_str(), callees);
    }
    let mut recursive = HashSet::new();
    for name in edges.keys().copied() {
        let mut seen = HashSet::new();
        let mut stack: Vec<&str> = edges.get(name).cloned().unwrap_or_default();
        while let Some(callee) = stack.pop() {
            if callee == name {
                recursive.insert(name.to_owned());
                break;
            }
            if !seen.insert(callee) {
                continue;
            }
            if let Some(next) = edges.get(callee) {
                stack.extend(next.iter().copied());
            }
        }
    }
    recursive
}

/// Bodies that may be copied into their call sites.
fn inline_candidates(
    program: &MirProgram,
    recursive: &HashSet<String>,
) -> HashMap<String, MirFunction> {
    let mut candidates = HashMap::new();
    let callbacks: HashSet<_> = program
        .functions
        .iter()
        .filter_map(|f| super::parallel::callback(&f.name))
        .collect();
    for function in &program.functions {
        if function.name == "main" || recursive.contains(&function.name) {
            continue;
        }
        let limit = if callbacks.contains(function.name.as_str()) {
            WORKER_INLINE_LIMIT
        } else {
            INLINE_INSTRUCTION_LIMIT
        };
        if function.blocks.is_empty() || instruction_count(function) > limit {
            continue;
        }
        // A handler frame is bound to the function that allocated it, and an
        // abort unwinds through that function's epilogue, so effectful bodies
        // stay where they are. Every unoptimized function carries an unreachable
        // abort epilogue, so only instructions decide.
        let effectful = function
            .blocks
            .iter()
            .any(|block| block.instructions.iter().any(is_effect_inst));
        if effectful {
            continue;
        }
        // Ownership is verified per function. Restricting inlining to values the
        // analysis ignores keeps a copy free of buffer, slice, string and
        // aggregate state that would have to be re-proven at the call site.
        let scalar = function.params.iter().all(|ty| is_scalar(*ty))
            && is_scalar(function.return_type)
            && function.values.iter().all(|ty| is_scalar(*ty))
            && function.locals.iter().all(|ty| is_scalar(*ty));
        if scalar {
            candidates.insert(function.name.clone(), function.clone());
        }
    }
    candidates
}

fn inline_calls(function: &mut MirFunction, bodies: &HashMap<String, MirFunction>) {
    let mut budget = INLINE_BUDGET;
    for _ in 0..INLINE_ROUNDS {
        let mut changed = false;
        let mut block = 0;
        while block < function.blocks.len() {
            let mut index = 0;
            while index < function.blocks[block].instructions.len() {
                let instruction = function.blocks[block].instructions[index].clone();
                let MirInst::Call {
                    dst,
                    function: callee,
                    args,
                } = instruction
                else {
                    index += 1;
                    continue;
                };
                let Some(body) = bodies.get(&callee) else {
                    index += 1;
                    continue;
                };
                let cost = instruction_count(body);
                if cost > budget
                    || (cost > INLINE_INSTRUCTION_LIMIT
                        && super::parallel::callback(&function.name) != Some(callee.as_str()))
                {
                    index += 1;
                    continue;
                }
                budget -= cost;
                inline_call(function, block, index, body, args, dst, None);
                changed = true;
                // The call and the rest of the block moved away; resume at the
                // next block so the new blocks are visited by this round.
                break;
            }
            block += 1;
        }
        if !changed {
            break;
        }
    }
}

/// Replaces one call with a renamed copy of the callee body.
///
/// The caller block is split: it jumps to the copied entry block, every copied
/// `return` jumps to a fresh continuation block whose parameter becomes the
/// call result, and the original tail lives there. Renaming gives every copied
/// value a fresh id, which keeps the SSA "defined exactly once" invariant, and
/// the continuation is dominated by the split block, which keeps the
/// dominance-dependent ownership checks true.
///
/// The new blocks are spliced in directly after the split block. Both backends
/// materialize instruction destinations while walking blocks in index order, so
/// a block may only use values defined by an earlier block; appending the copy
/// at the end would let later blocks use values that are still undefined in
/// that order.
///
/// `propagate_target` retargets the copy's `Propagate` terminators to a caller
/// block. A copied body that leaves an abort pending must unwind to the handler
/// the caller had active at the call site, not leave through the caller's own
/// epilogue, so callers that inline abortable callees pass that block here.
///
/// The callee's body may contain `handle` expressions; their `HandlerEnter`
/// instructions record unwind targets that are not terminator edges, so every
/// such target after the split point shifts with the splice like a terminator
/// target.
fn inline_call(
    function: &mut MirFunction,
    block: BlockId,
    index: usize,
    callee: &MirFunction,
    args: Vec<ValueId>,
    result: ValueId,
    propagate_target: Option<BlockId>,
) {
    let mut values = Vec::with_capacity(callee.values.len());
    for ty in &callee.values {
        function.values.push(*ty);
        values.push(function.values.len() - 1);
    }

    // Locals are per function, so the copy gets ids of its own instead of
    // writing the callee's slots.
    let mut locals = Vec::with_capacity(callee.locals.len());
    for ty in &callee.locals {
        function.locals.push(*ty);
        locals.push(function.locals.len() - 1);
    }

    let entry = block + 1;
    let mut copies = Vec::with_capacity(callee.blocks.len());
    for callee_block in &callee.blocks {
        let mut copy = callee_block.clone();
        for param in &mut copy.params {
            *param = values[*param];
        }
        for inst in &mut copy.instructions {
            for_each_value(inst, &mut |value| *value = values[*value]);
            for_each_local(inst, &mut |local| *local = locals[*local]);
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                *unwind += entry;
            }
        }
        if let Some(terminator) = &mut copy.terminator {
            for_each_terminator_value(terminator, &mut |value| *value = values[*value]);
            for_each_target(terminator, &mut |target| *target += entry);
        }
        copies.push(copy);
    }

    let continuation = entry + copies.len();
    let shift = copies.len() + 1;
    let propagate = propagate_target.map(|target| {
        if target > block {
            target + shift
        } else {
            target
        }
    });
    for copy in &mut copies {
        if let Some(Terminator::Return { value }) = copy.terminator {
            copy.terminator = Some(Terminator::Jump {
                target: continuation,
                args: vec![value],
            });
        } else if let (Some(target), true) = (
            propagate,
            matches!(copy.terminator, Some(Terminator::Propagate)),
        ) {
            copy.terminator = Some(Terminator::Jump {
                target,
                args: Vec::new(),
            });
        }
    }

    let tail = function.blocks[block].instructions.split_off(index + 1);
    function.blocks[block].instructions.pop();
    let tail_terminator = function.blocks[block].terminator.take().map(|terminator| {
        let mut terminator = terminator;
        for_each_target(&mut terminator, &mut |target| {
            if *target > block {
                *target += shift;
            }
        });
        terminator
    });
    // Every edge whose target follows the split point moves with it, including
    // edges from earlier blocks that branch forward into the region, and the
    // unwind targets recorded by handler entries rather than terminators. The
    // split block's own terminator is already gone; its remaining
    // instructions can still carry one.
    for (other, candidate) in function.blocks.iter_mut().enumerate() {
        for inst in &mut candidate.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                if *unwind > block {
                    *unwind += shift;
                }
            }
        }
        if other == block {
            continue;
        }
        if let Some(terminator) = &mut candidate.terminator {
            for_each_target(terminator, &mut |target| {
                if *target > block {
                    *target += shift;
                }
            });
        }
    }

    let mut inserted = copies;
    inserted.push(MirBlock {
        params: vec![result],
        instructions: tail,
        terminator: tail_terminator,
    });
    function.blocks.splice(entry..entry, inserted);
    function.blocks[block].terminator = Some(Terminator::Jump {
        target: entry,
        args,
    });
}

fn simplify(function: &mut MirFunction) {
    for _ in 0..SIMPLIFY_ROUNDS {
        let mut changed = fold(function);
        changed |= remove_unreachable_blocks(function);
        changed |= dead_code_elimination(function);
        changed |= compact_values(function);
        if !changed {
            break;
        }
    }
}

fn replace_block(function: &mut MirFunction, index: BlockId) -> MirBlock {
    std::mem::replace(
        &mut function.blocks[index],
        MirBlock {
            params: Vec::new(),
            instructions: Vec::new(),
            terminator: None,
        },
    )
}

/// Constant folding, algebraic identities and constant branch elimination.
fn fold(function: &mut MirFunction) -> bool {
    let mut changed = false;
    let mut aliases: HashMap<ValueId, ValueId> = HashMap::new();
    for block_index in 0..function.blocks.len() {
        let mut block = replace_block(function, block_index);
        let mut known: HashMap<ValueId, i64> = HashMap::new();
        let mut floats: HashMap<ValueId, f64> = HashMap::new();
        let mut removed: HashSet<usize> = HashSet::new();
        for index in 0..block.instructions.len() {
            let Some(dst) = block.instructions[index].destination() else {
                continue;
            };
            let rewrite = match &block.instructions[index] {
                MirInst::Const { value, .. } => {
                    known.insert(dst, *value);
                    None
                }
                MirInst::FloatConst { value, .. } => {
                    floats.insert(dst, *value);
                    None
                }
                MirInst::Unary { op, value, .. } => match op {
                    UnaryOp::Neg if function.values[*value] == Type::F64 => {
                        floats.get(value).map(|x| Rewrite::Float(-x))
                    }
                    UnaryOp::Neg => known
                        .get(value)
                        .map(|x| Rewrite::Constant(x.wrapping_neg())),
                    UnaryOp::Not => known
                        .get(value)
                        .map(|x| Rewrite::Constant(i64::from(*x == 0))),
                    UnaryOp::ToF64 => known.get(value).map(|x| Rewrite::Float(*x as f64)),
                    UnaryOp::ToI64 => floats.get(value).map(|x| Rewrite::Constant(*x as i64)),
                },
                // Integer identities such as x * 0 and x + 0 are unsound for
                // NaNs, infinities and signed zero. Fold only two known inputs.
                MirInst::Binary {
                    op, left, right, ..
                } if function.values[*left] == Type::F64 => floats
                    .get(left)
                    .zip(floats.get(right))
                    .map(|(&a, &b)| fold_float(*op, a, b)),
                MirInst::Binary {
                    op, left, right, ..
                } => {
                    let left_value = known.get(left).copied();
                    let right_value = known.get(right).copied();
                    simplify_binary(*op, *left, *right, left_value, right_value)
                }
                _ => None,
            };
            match rewrite {
                Some(Rewrite::Constant(value)) => {
                    block.instructions[index] = MirInst::Const { dst, value };
                    known.insert(dst, value);
                    changed = true;
                }
                Some(Rewrite::Float(value)) => {
                    block.instructions[index] = MirInst::FloatConst { dst, value };
                    floats.insert(dst, value);
                    changed = true;
                }
                Some(Rewrite::Alias(source)) => {
                    aliases.insert(dst, source);
                    removed.insert(index);
                    changed = true;
                }
                None => {}
            }
        }
        if !removed.is_empty() {
            let instructions = std::mem::take(&mut block.instructions);
            block.instructions = instructions
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !removed.contains(index))
                .map(|(_, inst)| inst)
                .collect();
        }
        if let Some(terminator) = block.terminator.take() {
            block.terminator = Some(match terminator {
                Terminator::Branch {
                    condition,
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                } => match known.get(&condition) {
                    Some(0) => {
                        changed = true;
                        Terminator::Jump {
                            target: else_target,
                            args: else_args,
                        }
                    }
                    Some(_) => {
                        changed = true;
                        Terminator::Jump {
                            target: then_target,
                            args: then_args,
                        }
                    }
                    None => Terminator::Branch {
                        condition,
                        then_target,
                        then_args,
                        else_target,
                        else_args,
                    },
                },
                other => other,
            });
        }
        function.blocks[block_index] = block;
    }
    if !aliases.is_empty() {
        for block in &mut function.blocks {
            for inst in &mut block.instructions {
                for_each_use(inst, &mut |value| *value = resolve(&aliases, *value));
            }
            if let Some(terminator) = &mut block.terminator {
                for_each_terminator_value(terminator, &mut |value| {
                    *value = resolve(&aliases, *value)
                });
            }
        }
    }
    changed
}

fn fold_float(op: BinOp, a: f64, b: f64) -> Rewrite {
    match op {
        BinOp::Add => Rewrite::Float(a + b),
        BinOp::Sub => Rewrite::Float(a - b),
        BinOp::Mul => Rewrite::Float(a * b),
        BinOp::Div => Rewrite::Float(a / b),
        BinOp::Eq => Rewrite::Constant(i64::from(a == b)),
        BinOp::Ne => Rewrite::Constant(i64::from(a != b)),
        BinOp::Lt => Rewrite::Constant(i64::from(a < b)),
        BinOp::Le => Rewrite::Constant(i64::from(a <= b)),
        BinOp::Gt => Rewrite::Constant(i64::from(a > b)),
        BinOp::Ge => Rewrite::Constant(i64::from(a >= b)),
        BinOp::And | BinOp::Or | BinOp::Rem | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
            unreachable!("validated MIR has no floating-point remainder or bitwise operation")
        }
    }
}

/// Folds or simplifies one binary operation. A replaced value keeps its
/// destination, so the value count and the SSA numbering stay intact.
fn simplify_binary(
    op: BinOp,
    left: ValueId,
    right: ValueId,
    left_value: Option<i64>,
    right_value: Option<i64>,
) -> Option<Rewrite> {
    if let (Some(left_value), Some(right_value)) = (left_value, right_value) {
        return fold_binary(op, left_value, right_value).map(Rewrite::Constant);
    }
    match op {
        BinOp::Add if right_value == Some(0) => Some(Rewrite::Alias(left)),
        BinOp::Add if left_value == Some(0) => Some(Rewrite::Alias(right)),
        BinOp::Sub if right_value == Some(0) => Some(Rewrite::Alias(left)),
        BinOp::Mul if left_value == Some(0) || right_value == Some(0) => Some(Rewrite::Constant(0)),
        BinOp::Mul if right_value == Some(1) => Some(Rewrite::Alias(left)),
        BinOp::Mul if left_value == Some(1) => Some(Rewrite::Alias(right)),
        // The checked division blocks trap before this instruction is reached,
        // so a literal divisor of one cannot hide a trap here.
        BinOp::Div if right_value == Some(1) => Some(Rewrite::Alias(left)),
        BinOp::BitAnd if left_value == Some(0) || right_value == Some(0) => {
            Some(Rewrite::Constant(0))
        }
        BinOp::BitAnd if right_value == Some(-1) || left == right => Some(Rewrite::Alias(left)),
        BinOp::BitAnd if left_value == Some(-1) => Some(Rewrite::Alias(right)),
        BinOp::BitOr if right_value == Some(0) || left == right => Some(Rewrite::Alias(left)),
        BinOp::BitOr if left_value == Some(0) => Some(Rewrite::Alias(right)),
        BinOp::BitOr if left_value == Some(-1) || right_value == Some(-1) => {
            Some(Rewrite::Constant(-1))
        }
        BinOp::BitXor if left == right => Some(Rewrite::Constant(0)),
        BinOp::BitXor if right_value == Some(0) => Some(Rewrite::Alias(left)),
        BinOp::BitXor if left_value == Some(0) => Some(Rewrite::Alias(right)),
        _ => None,
    }
}

/// Evaluates a binary operation on constants with the same wrapping arithmetic
/// and traps the generated code has.
fn fold_binary(op: BinOp, left: i64, right: i64) -> Option<i64> {
    let value = match op {
        BinOp::And | BinOp::Or => return None,
        BinOp::Add => left.wrapping_add(right),
        BinOp::Sub => left.wrapping_sub(right),
        BinOp::Mul => left.wrapping_mul(right),
        // `checked_*` returns None exactly where the runtime traps.
        BinOp::Div => left.checked_div(right)?,
        BinOp::Rem => left.checked_rem(right)?,
        BinOp::BitAnd => left & right,
        BinOp::BitOr => left | right,
        BinOp::BitXor => left ^ right,
        BinOp::Eq => i64::from(left == right),
        BinOp::Ne => i64::from(left != right),
        BinOp::Lt => i64::from(left < right),
        BinOp::Le => i64::from(left <= right),
        BinOp::Gt => i64::from(left > right),
        BinOp::Ge => i64::from(left >= right),
    };
    Some(value)
}

fn resolve(aliases: &HashMap<ValueId, ValueId>, mut value: ValueId) -> ValueId {
    let mut steps = 0;
    while let Some(&next) = aliases.get(&value) {
        if next == value || steps > aliases.len() {
            break;
        }
        value = next;
        steps += 1;
    }
    value
}

fn remove_unreachable_blocks(function: &mut MirFunction) -> bool {
    let count = function.blocks.len();
    if count == 0 {
        return false;
    }
    let mut reachable = vec![false; count];
    let mut queue = VecDeque::from([0usize]);
    reachable[0] = true;
    // A handle's unwind block is referenced by its `HandlerEnter` rather than
    // by a terminator, so it stays even when no handler aborts in this body.
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                if *unwind < count && !reachable[*unwind] {
                    reachable[*unwind] = true;
                    queue.push_back(*unwind);
                }
            }
        }
    }
    while let Some(index) = queue.pop_front() {
        let mut targets = Vec::new();
        if let Some(terminator) = &function.blocks[index].terminator {
            targets.extend(terminator.successors());
        }
        for target in targets {
            if target < count && !reachable[target] {
                reachable[target] = true;
                queue.push_back(target);
            }
        }
    }
    if reachable.iter().all(|reachable| *reachable) {
        return false;
    }
    let mut map = vec![BlockId::MAX; count];
    let mut blocks = Vec::new();
    for (index, block) in std::mem::take(&mut function.blocks).into_iter().enumerate() {
        if reachable[index] {
            map[index] = blocks.len();
            blocks.push(block);
        }
    }
    for block in &mut blocks {
        for inst in &mut block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                *unwind = map[*unwind];
            }
        }
        if let Some(terminator) = &mut block.terminator {
            for_each_target(terminator, &mut |target| *target = map[*target]);
        }
    }
    function.blocks = blocks;
    true
}

fn dead_code_elimination(function: &mut MirFunction) -> bool {
    let mut definitions: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (index, inst) in block.instructions.iter().enumerate() {
            if let Some(dst) = inst.destination() {
                definitions.insert(dst, (block_index, index));
            }
        }
    }
    let mut live = function
        .blocks
        .iter()
        .map(|block| vec![false; block.instructions.len()])
        .collect::<Vec<_>>();
    let mut work = VecDeque::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (index, inst) in block.instructions.iter().enumerate() {
            if has_side_effect(inst) {
                work.push_back((block_index, index));
            }
        }
    }
    for block in &function.blocks {
        if let Some(terminator) = &block.terminator {
            terminator_uses(terminator, &mut |value| {
                if let Some(&definition) = definitions.get(&value) {
                    work.push_back(definition);
                }
            });
        }
    }
    while let Some((block_index, index)) = work.pop_front() {
        if std::mem::replace(&mut live[block_index][index], true) {
            continue;
        }
        inst_uses(
            &function.blocks[block_index].instructions[index],
            &mut |value| {
                if let Some(&(def_block, def_index)) = definitions.get(&value) {
                    if !live[def_block][def_index] {
                        work.push_back((def_block, def_index));
                    }
                }
            },
        );
    }
    let mut changed = false;
    for (block_index, block) in function.blocks.iter_mut().enumerate() {
        if live[block_index].iter().all(|live| *live) {
            continue;
        }
        changed = true;
        let instructions = std::mem::take(&mut block.instructions);
        block.instructions = instructions
            .into_iter()
            .enumerate()
            .filter(|(index, _)| live[block_index][*index])
            .map(|(_, inst)| inst)
            .collect();
    }
    changed
}

/// Instructions whose removal cannot change what the program does. Anything
/// that writes memory or a local, allocates, frees, calls or reads input is a
/// root. Bounds-checked buffer reads stay roots so an unused access still
/// traps like it did before optimization.
fn has_side_effect(inst: &MirInst) -> bool {
    !matches!(
        inst,
        MirInst::Const { .. }
            | MirInst::FloatConst { .. }
            | MirInst::FuncAddr { .. }
            | MirInst::CStr { .. }
            | MirInst::Unary { .. }
            | MirInst::Binary { .. }
            | MirInst::Struct { .. }
            | MirInst::Variant { .. }
            | MirInst::Tag { .. }
            | MirInst::Payload { .. }
            | MirInst::FieldGet { .. }
            | MirInst::LocalGet { .. }
    )
}

/// Renumbers SSA values so `validate` still sees each value defined once and
/// every index inside `values`.
fn compact_values(function: &mut MirFunction) -> bool {
    let mut keep = vec![false; function.values.len()];
    for block in &function.blocks {
        for param in &block.params {
            keep[*param] = true;
        }
        for inst in &block.instructions {
            if let Some(dst) = inst.destination() {
                keep[dst] = true;
            }
            inst_uses(inst, &mut |value| keep[value] = true);
        }
        if let Some(terminator) = &block.terminator {
            terminator_uses(terminator, &mut |value| keep[value] = true);
        }
    }
    if keep.iter().all(|keep| *keep) {
        return false;
    }
    let mut map = vec![ValueId::MAX; function.values.len()];
    let mut values = Vec::new();
    for (value, kept) in keep.iter().enumerate() {
        if *kept {
            map[value] = values.len();
            values.push(function.values[value]);
        }
    }
    for block in &mut function.blocks {
        for param in &mut block.params {
            *param = map[*param];
        }
        for inst in &mut block.instructions {
            for_each_value(inst, &mut |value| *value = map[*value]);
        }
        if let Some(terminator) = &mut block.terminator {
            for_each_terminator_value(terminator, &mut |value| *value = map[*value]);
        }
    }
    function.values = values;
    true
}

fn inst_uses(inst: &MirInst, f: &mut impl FnMut(ValueId)) {
    match inst {
        MirInst::Struct { fields, .. } | MirInst::Variant { fields, .. } => {
            for (_, value) in fields {
                f(*value);
            }
        }
        MirInst::Tag { base, .. }
        | MirInst::Payload { base, .. }
        | MirInst::FieldGet { base, .. } => f(*base),
        MirInst::FieldSet { value, .. } => f(*value),
        MirInst::Unary { value, .. } => f(*value),
        MirInst::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        MirInst::CallIndirect { callee, args, .. } => {
            f(*callee);
            for arg in args {
                f(*arg);
            }
        }
        MirInst::Call { args, .. } => {
            for arg in args {
                f(*arg);
            }
        }
        MirInst::LocalSet { value, .. } => f(*value),
        MirInst::BufferAlloc { len, fill, .. } => {
            f(*len);
            f(*fill);
        }
        MirInst::BytesOf { string, .. } => f(*string),
        MirInst::Subslice { buffer, start, end, .. } => {
            f(*buffer);
            f(*start);
            f(*end);
        }
        MirInst::BufferLen { buffer, .. } => f(*buffer),
        MirInst::BufferLoad { buffer, index, .. } => {
            f(*buffer);
            f(*index);
        }
        MirInst::BufferStore {
            buffer,
            index,
            value,
        } => {
            f(*buffer);
            f(*index);
            f(*value);
        }
        MirInst::BufferFree { buffer } => f(*buffer),
        MirInst::WriteByte { byte, .. } => f(*byte),
        MirInst::Arg { index, .. } => f(*index),
        MirInst::EffectDispatch { frame, args, .. } => {
            f(*frame);
            for arg in args {
                f(*arg);
            }
        }
        MirInst::EffectAbort { frame, value } => {
            f(*frame);
            f(*value);
        }
        MirInst::HandlerEnter { captures, .. } => {
            for capture in captures {
                f(*capture);
            }
        }
        MirInst::HandlerExit { frame } => f(*frame),
        MirInst::FrameLoad { frame, .. } => f(*frame),
        MirInst::FrameStore { frame, value, .. } => {
            f(*frame);
            f(*value);
        }
        MirInst::Const { .. }
        | MirInst::FloatConst { .. }
        | MirInst::FuncAddr { .. }
        | MirInst::CStr { .. }
        | MirInst::LocalGet { .. }
        | MirInst::EffectFind { .. }
        | MirInst::EffectPending { .. }
        | MirInst::EffectTake { .. }
        | MirInst::ReadByte { .. } => {}
    }
}

fn for_each_destination(inst: &mut MirInst, f: &mut impl FnMut(&mut ValueId)) {
    match inst {
        MirInst::Variant { dst, .. }
        | MirInst::Tag { dst, .. }
        | MirInst::Payload { dst, .. }
        | MirInst::Struct { dst, .. }
        | MirInst::FieldGet { dst, .. }
        | MirInst::CStr { dst, .. }
        | MirInst::Const { dst, .. }
        | MirInst::FloatConst { dst, .. }
        | MirInst::Unary { dst, .. }
        | MirInst::Binary { dst, .. }
        | MirInst::FuncAddr { dst, .. }
        | MirInst::CallIndirect { dst, .. }
        | MirInst::Call { dst, .. }
        | MirInst::LocalGet { dst, .. }
        | MirInst::BytesOf { dst, .. }
        | MirInst::Subslice { dst, .. }
        | MirInst::BufferAlloc { dst, .. }
        | MirInst::BufferLen { dst, .. }
        | MirInst::BufferLoad { dst, .. }
        | MirInst::ReadByte { dst }
        | MirInst::WriteByte { dst, .. }
        | MirInst::Arg { dst, .. }
        | MirInst::EffectFind { dst, .. }
        | MirInst::EffectPending { dst }
        | MirInst::EffectTake { dst }
        | MirInst::HandlerEnter { dst, .. }
        | MirInst::FrameLoad { dst, .. } => f(dst),
        MirInst::FieldSet { .. }
        | MirInst::LocalSet { .. }
        | MirInst::BufferStore { .. }
        | MirInst::BufferFree { .. }
        | MirInst::EffectAbort { .. }
        | MirInst::EffectDispatch { .. }
        | MirInst::HandlerExit { .. }
        | MirInst::FrameStore { .. } => {}
    }
}

fn for_each_use(inst: &mut MirInst, f: &mut impl FnMut(&mut ValueId)) {
    match inst {
        MirInst::Struct { fields, .. } | MirInst::Variant { fields, .. } => {
            for (_, value) in fields.iter_mut() {
                f(value);
            }
        }
        MirInst::Tag { base, .. }
        | MirInst::Payload { base, .. }
        | MirInst::FieldGet { base, .. } => f(base),
        MirInst::FieldSet { value, .. } | MirInst::LocalSet { value, .. } => f(value),
        MirInst::Unary { value, .. } => f(value),
        MirInst::Binary { left, right, .. } => {
            f(left);
            f(right);
        }
        MirInst::CallIndirect { callee, args, .. } => {
            f(callee);
            for arg in args {
                f(arg);
            }
        }
        MirInst::Call { args, .. } => {
            for arg in args.iter_mut() {
                f(arg);
            }
        }
        MirInst::BufferAlloc { len, fill, .. } => {
            f(len);
            f(fill);
        }
        MirInst::BytesOf { string, .. } => f(string),
        MirInst::Subslice { buffer, start, end, .. } => {
            f(buffer);
            f(start);
            f(end);
        }
        MirInst::BufferLen { buffer, .. } => f(buffer),
        MirInst::BufferLoad { buffer, index, .. } => {
            f(buffer);
            f(index);
        }
        MirInst::BufferStore {
            buffer,
            index,
            value,
        } => {
            f(buffer);
            f(index);
            f(value);
        }
        MirInst::BufferFree { buffer } => f(buffer),
        MirInst::WriteByte { byte, .. } => f(byte),
        MirInst::Arg { index, .. } => f(index),
        MirInst::EffectDispatch { frame, args, .. } => {
            f(frame);
            for arg in args.iter_mut() {
                f(arg);
            }
        }
        MirInst::EffectAbort { frame, value } => {
            f(frame);
            f(value);
        }
        MirInst::HandlerEnter { captures, .. } => {
            for capture in captures.iter_mut() {
                f(capture);
            }
        }
        MirInst::HandlerExit { frame } => f(frame),
        MirInst::FrameLoad { frame, .. } => f(frame),
        MirInst::FrameStore { frame, value, .. } => {
            f(frame);
            f(value);
        }
        MirInst::Const { .. }
        | MirInst::FloatConst { .. }
        | MirInst::FuncAddr { .. }
        | MirInst::CStr { .. }
        | MirInst::LocalGet { .. }
        | MirInst::EffectFind { .. }
        | MirInst::EffectPending { .. }
        | MirInst::EffectTake { .. }
        | MirInst::ReadByte { .. } => {}
    }
}

fn for_each_local(inst: &mut MirInst, f: &mut impl FnMut(&mut super::LocalId)) {
    match inst {
        MirInst::FieldSet { local, .. }
        | MirInst::LocalGet { local, .. }
        | MirInst::LocalSet { local, .. } => f(local),
        MirInst::Variant { .. }
        | MirInst::Tag { .. }
        | MirInst::Payload { .. }
        | MirInst::Struct { .. }
        | MirInst::FieldGet { .. }
        | MirInst::FuncAddr { .. }
        | MirInst::CStr { .. }
        | MirInst::Const { .. }
        | MirInst::FloatConst { .. }
        | MirInst::Unary { .. }
        | MirInst::Binary { .. }
        | MirInst::CallIndirect { .. }
        | MirInst::Call { .. }
        | MirInst::BytesOf { .. }
        | MirInst::Subslice { .. }
        | MirInst::BufferAlloc { .. }
        | MirInst::BufferLen { .. }
        | MirInst::BufferLoad { .. }
        | MirInst::BufferStore { .. }
        | MirInst::BufferFree { .. }
        | MirInst::ReadByte { .. }
        | MirInst::WriteByte { .. }
        | MirInst::Arg { .. }
        | MirInst::EffectFind { .. }
        | MirInst::EffectPending { .. }
        | MirInst::EffectAbort { .. }
        | MirInst::EffectTake { .. }
        | MirInst::EffectDispatch { .. }
        | MirInst::HandlerEnter { .. }
        | MirInst::HandlerExit { .. }
        | MirInst::FrameLoad { .. }
        | MirInst::FrameStore { .. } => {}
    }
}

fn for_each_value(inst: &mut MirInst, f: &mut impl FnMut(&mut ValueId)) {
    for_each_destination(inst, &mut *f);
    for_each_use(inst, &mut *f);
}

fn for_each_terminator_value(terminator: &mut Terminator, f: &mut impl FnMut(&mut ValueId)) {
    match terminator {
        Terminator::Jump { args, .. } => {
            for arg in args.iter_mut() {
                f(arg);
            }
        }
        Terminator::Branch {
            condition,
            then_args,
            else_args,
            ..
        } => {
            f(condition);
            for arg in then_args.iter_mut() {
                f(arg);
            }
            for arg in else_args.iter_mut() {
                f(arg);
            }
        }
        Terminator::Return { value } => f(value),
        Terminator::RuntimeError { .. } | Terminator::Propagate => {}
    }
}

fn for_each_target(terminator: &mut Terminator, f: &mut impl FnMut(&mut BlockId)) {
    match terminator {
        Terminator::Jump { target, .. } => f(target),
        Terminator::Branch {
            then_target,
            else_target,
            ..
        } => {
            f(then_target);
            f(else_target);
        }
        Terminator::Return { .. } | Terminator::RuntimeError { .. } | Terminator::Propagate => {}
    }
}

fn terminator_targets(terminator: &Terminator, f: &mut impl FnMut(BlockId)) {
    terminator.successors().for_each(f);
}

fn terminator_uses(terminator: &Terminator, f: &mut impl FnMut(ValueId)) {
    match terminator {
        Terminator::Jump { args, .. } => {
            for arg in args {
                f(*arg);
            }
        }
        Terminator::Branch {
            condition,
            then_args,
            else_args,
            ..
        } => {
            f(*condition);
            for arg in then_args.iter().chain(else_args) {
                f(*arg);
            }
        }
        Terminator::Return { value } => f(*value),
        Terminator::RuntimeError { .. } | Terminator::Propagate => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::{build_function, validate};
    use super::*;
    use crate::v2::{hir, jit, syntax};

    /// Lowers a source file without optimizing it, so each test can observe the
    /// passes instead of only their combined result.
    fn lower(source: &str) -> MirProgram {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        MirProgram {
            effects: hir.effects.clone(),
            functions: hir
                .functions
                .iter()
                .map(|function| build_function(function, &HashSet::new(), &[], false).unwrap())
                .collect(),
            externs: hir.externs.clone(),
            structs: hir.structs.clone(),
        }
    }

    fn optimized(source: &str) -> MirProgram {
        let mut program = lower(source);
        optimize(&mut program);
        validate(&program).unwrap();
        program
    }

    fn function<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
        program
            .functions
            .iter()
            .find(|function| function.name == name)
            .unwrap()
    }

    fn instructions(program: &MirProgram, name: &str) -> Vec<MirInst> {
        function(program, name)
            .blocks
            .iter()
            .flat_map(|block| block.instructions.iter().cloned())
            .collect()
    }

    fn count(program: &MirProgram, name: &str, wanted: impl Fn(&MirInst) -> bool) -> usize {
        instructions(program, name)
            .iter()
            .filter(|inst| wanted(inst))
            .count()
    }

    fn calls(program: &MirProgram, name: &str) -> usize {
        count(program, name, |inst| matches!(inst, MirInst::Call { .. }))
    }

    fn callee_calls(program: &MirProgram, name: &str, callee: &str) -> usize {
        count(
            program,
            name,
            |inst| matches!(inst, MirInst::Call { function, .. } if function == callee),
        )
    }

    fn binaries(program: &MirProgram, name: &str) -> usize {
        count(program, name, |inst| matches!(inst, MirInst::Binary { .. }))
    }

    fn has_branch(program: &MirProgram, name: &str) -> bool {
        function(program, name)
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Some(Terminator::Branch { .. })))
    }

    fn has_runtime_error(program: &MirProgram, name: &str) -> bool {
        function(program, name)
            .blocks
            .iter()
            .any(|block| matches!(block.terminator, Some(Terminator::RuntimeError { .. })))
    }

    #[test]
    fn folds_constant_arithmetic() {
        let program = optimized("fn main() i64 { 2 + 3 * 4 }");
        assert_eq!(binaries(&program, "main"), 0);
        assert_eq!(jit::execute(&program).unwrap(), 14);
    }

    #[test]
    fn folds_algebraic_identities() {
        for (expression, expected) in [
            ("x * 0", 0),
            ("0 * x", 0),
            ("x * 1", 9),
            ("1 * x", 9),
            ("x + 0", 9),
            ("0 + x", 9),
            ("x - 0", 9),
        ] {
            let source = format!("fn main() i64 {{ let x = arg(0); {expression} }}");
            let program = optimized(&source);
            assert_eq!(binaries(&program, "main"), 0, "{expression}");
            let result = jit::execute_with_args(&program, &["9".to_owned()]).unwrap();
            assert_eq!(result, expected, "{expression}");
        }
    }

    #[test]
    fn keeps_division_results_with_a_literal_divisor() {
        // The checked division blocks define their operands in an earlier
        // block, so the literal divisor is not folded here; the result and the
        // trap edges must still be right.
        let program = optimized("fn main() i64 { let x = arg(0); x / 1 }");
        assert_eq!(
            jit::execute_with_args(&program, &["9".to_owned()]).unwrap(),
            9
        );
    }

    #[test]
    fn eliminates_constant_branches() {
        let program = optimized("fn main() i64 { if 1 < 2 { 3 } else { 4 } }");
        assert!(!has_branch(&program, "main"));
        assert_eq!(jit::execute(&program).unwrap(), 3);
    }

    #[test]
    fn removes_unreachable_blocks() {
        let program = optimized("fn main() i64 { if true { 3 } else { 41 } }");
        let values = instructions(&program, "main")
            .iter()
            .filter_map(|inst| match inst {
                MirInst::Const { value, .. } => Some(*value),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(!values.contains(&41), "{values:?}");
        assert_eq!(jit::execute(&program).unwrap(), 3);
    }

    #[test]
    fn removes_unused_pure_instructions() {
        let program = optimized("struct P { x i64 } fn main() i64 { let p = P { x: 1 }; 7 }");
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::Struct { .. }
            )),
            0
        );
        assert_eq!(jit::execute(&program).unwrap(), 7);
    }

    #[test]
    fn keeps_effectful_instructions() {
        // The struct write, the allocation and the free are unused by value but
        // must survive: dropping them would change ownership and memory.
        let program = optimized(
            "struct Point { x i64 }
             fn main() i64 { mut p = Point { x: 1 }; p.x = 2; let b = buffer(2, 3); 9 }",
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::FieldSet { .. }
            )),
            1
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::BufferAlloc { .. }
            )),
            1
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::BufferFree { .. }
            )),
            1
        );
        let _ = program;
    }

    #[test]
    fn inlines_small_leaf_functions() {
        let program = optimized(
            "fn inc(x i64) i64 { x + 1 }
             fn twice(x i64) i64 { inc(inc(x)) }
             fn main() i64 { twice(20) }",
        );
        assert_eq!(calls(&program, "main"), 0);
        assert_eq!(jit::execute(&program).unwrap(), 22);
    }

    #[test]
    fn keeps_recursive_functions_as_calls() {
        let program = optimized(
            "fn fib(n i64) i64 { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
             fn main() i64 { fib(10) }",
        );
        assert_eq!(calls(&program, "main"), 1);
        assert_eq!(jit::execute(&program).unwrap(), 55);
    }

    #[test]
    fn does_not_inline_into_recursive_callers() {
        let program = optimized(
            "fn inc(x i64) i64 { x + 1 }
             fn down(n i64) i64 { if n == 0 { 0 } else { inc(down(n - 1)) } }
             fn main() i64 { down(3) }",
        );
        assert_eq!(callee_calls(&program, "down", "inc"), 1);
        assert_eq!(jit::execute(&program).unwrap(), 3);
    }

    #[test]
    fn inlines_small_functions_with_locals() {
        let program = optimized(
            "fn sum(n i64) i64 { mut total = 0; for i in 0..n { total = total + i } total }
             fn main() i64 { sum(4) }",
        );
        assert_eq!(calls(&program, "main"), 0);
        assert_eq!(jit::execute(&program).unwrap(), 6);
    }

    #[test]
    fn keeps_large_functions_as_calls() {
        let mut source = String::from("fn grow(n i64) i64 { mut a = n; ");
        for _ in 0..12 {
            source.push_str("a = a + 1; ");
        }
        source.push_str("a } fn main() i64 { grow(0) }");
        let program = optimized(&source);
        assert!(
            instruction_count(function(&program, "grow")) > INLINE_INSTRUCTION_LIMIT,
            "{}",
            instruction_count(function(&program, "grow"))
        );
        assert_eq!(calls(&program, "main"), 1);
        assert_eq!(jit::execute(&program).unwrap(), 12);
    }

    #[test]
    fn keeps_functions_that_touch_buffers_as_calls() {
        let program = optimized(
            "fn first(a [i64]) i64 { a[0] }
             fn main() i64 { let b = buffer(1, 5); first(b) }",
        );
        assert_eq!(calls(&program, "main"), 1);
        assert_eq!(jit::execute(&program).unwrap(), 5);
    }

    #[test]
    fn folding_keeps_the_division_trap() {
        let program = optimized("fn main() i64 { 10 / (3 - 3) }");
        assert!(has_runtime_error(&program, "main"));
    }

    #[test]
    fn optimized_programs_still_verify_and_run() {
        for (source, expected) in [
            (
                "fn read(a [i64]) i64 { a[0] + a[0] + len(a) }
                 fn main() i64 {
                     let n = 4;
                     mut outer = buffer(n, 3);
                     mut sum = 0;
                     for i in 0..n { let inner = buffer(2, i); outer[i] = inner[1] + outer[i]; sum = sum + read(outer); }
                     sum
                 }",
                40,
            ),
            (
                "enum E { A, B(i64) }
                 fn main() i64 { let e = E::B(2); match e { E::A => 0, E::B(n) => n + 1 } }",
                3,
            ),
            (
                "struct P { x i64, y i64 }
                 fn sum(p P) i64 { p.x + p.y }
                 fn main() i64 { sum(P { x: 2, y: 5 }) }",
                7,
            ),
            (
                "fn main() i64 { let a = buffer(3, 5); if 1 < 2 { a[0] + a[1] } else { 0 } }",
                10,
            ),
        ] {
            let program = optimized(source);
            assert_eq!(jit::execute(&program).unwrap(), expected);
        }
    }

    #[test]
    fn unswitches_loop_invariant_branch() {
        let source = "fn run(base i64, n i64) i64 {
            mut delta = buffer(n, 7);
            mut sum = 0;
            for p in 0..n {
                let hin = if base == 0 { 1 } else { delta[p] };
                sum = sum + hin;
            }
            sum
        }
        fn main() i64 { run(0, 5) * 100 + run(1, 5) }";
        let program = optimized(source);
        assert_eq!(jit::execute(&program).unwrap(), 535);
    }

    #[test]
    fn inline_call_shifts_handler_enter_unwind_target() {
        let source = "
            effect Fail {
                op fail(x i64) i64
            }
            fn helper(x i64) i64 {
                handle { perform Fail::fail(x) } with { Fail::fail(c) => c * 10 }
            }
            fn main() i64 { helper(2) + helper(5) }
        ";
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let mut program = MirProgram {
            effects: hir.effects.clone(),
            functions: hir
                .functions
                .iter()
                .map(|f| build_function(f, &HashSet::new(), &hir.effects, false).unwrap())
                .collect(),
            externs: hir.externs.clone(),
            structs: hir.structs.clone(),
        };
        let helper = function(&program, "helper").clone();
        let main_fn = program
            .functions
            .iter_mut()
            .find(|f| f.name == "main")
            .unwrap();
        let before_calls: Vec<(BlockId, usize, Vec<ValueId>, ValueId)> = main_fn
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, blk)| {
                blk.instructions
                    .iter()
                    .enumerate()
                    .filter_map(move |(i, inst)| match inst {
                        MirInst::Call {
                            dst,
                            function: callee,
                            args,
                            ..
                        } if callee == "helper" => Some((b, i, args.clone(), *dst)),
                        _ => None,
                    })
            })
            .collect();
        assert_eq!(before_calls.len(), 2);
        for (block, index, args, dst) in before_calls.into_iter().rev() {
            inline_call(main_fn, block, index, &helper, args, dst, None);
            assert!(
                main_fn.blocks[block + 1..].iter().any(|blk| blk
                    .instructions
                    .iter()
                    .any(|inst| matches!(inst, MirInst::HandlerEnter { .. }))),
                "expected HandlerEnter in inlined copy"
            );
        }
        // Each inlined HandlerEnter.unwind must point to its own shifted block.
        for (b, blk) in main_fn.blocks.iter().enumerate() {
            for inst in &blk.instructions {
                if let MirInst::HandlerEnter { unwind, .. } = inst {
                    assert!(*unwind > b && *unwind < main_fn.blocks.len());
                }
            }
        }
        validate(&program).unwrap();
        optimize(&mut program);
        validate(&program).unwrap();
        assert_eq!(jit::execute(&program).unwrap(), 70);
    }

    #[test]
    fn optimizing_is_stable_and_idempotent() {
        let mut program = optimized(
            "fn inc(x i64) i64 { x + 1 }
             fn main() i64 { inc(2) + inc(3) }",
        );
        let before = program.clone();
        optimize(&mut program);
        validate(&program).unwrap();
        assert_eq!(
            program.functions[0].blocks.len(),
            before.functions[0].blocks.len()
        );
        assert_eq!(
            program.functions[0].values.len(),
            before.functions[0].values.len()
        );
    }
}
