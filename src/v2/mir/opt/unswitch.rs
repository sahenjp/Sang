//! Bounded MIR loop unswitching.
//!
//! When an inner natural loop contains a branch whose condition is loop-invariant
//! (either defined outside the loop or computed from loop-invariant scalar locals
//! and constants via pure, non-trapping operations), this pass hoists the
//! condition into the loop preheader and clones the loop into two specialized
//! copies: one where the branch is replaced by an unconditional jump to its
//! `then` target, and one where it is replaced by an unconditional jump to its
//! `else` target. The subsequent `simplify` pass then removes the dead arm in
//! each copy.

use super::{
    for_each_destination, for_each_target, for_each_terminator_value, for_each_use, inst_uses,
    is_effect_inst, is_scalar, terminator_uses, BlockId, MirFunction, MirInst, Terminator, ValueId,
};
use crate::v2::mir::cfg::{compute_cfg, compute_dominators, dominates, MAX_BLOCKS};
use crate::v2::mir::LocalId;
use crate::v2::syntax::BinOp;
use std::collections::{HashMap, HashSet};

/// Maximum number of MIR instructions in a single loop eligible for unswitching.
const MAX_LOOP_INSTRUCTIONS: usize = 160;

/// Maximum number of pure instructions hoisted to compute a loop-invariant condition.
const MAX_HOIST_INSTRUCTIONS: usize = 16;

/// Maximum number of loops unswitched per function to bound code growth.
const MAX_UNSWITCHES_PER_FUNCTION: usize = 4;

/// Unswitches eligible inner natural loops in `function`.
/// Returns `true` if at least one loop was unswitched.
pub(super) fn unswitch_loops(function: &mut MirFunction) -> bool {
    let mut changed = false;
    for _ in 0..MAX_UNSWITCHES_PER_FUNCTION {
        if !unswitch_one_loop(function) {
            break;
        }
        changed = true;
    }
    changed
}

struct Candidate {
    header: BlockId,
    preheader: BlockId,
    sorted_blocks: Vec<BlockId>,
    branch_block: BlockId,
    condition: ValueId,
    hoist_insts: Vec<(BlockId, usize)>,
}

fn unswitch_one_loop(function: &mut MirFunction) -> bool {
    if function.blocks.len() < 3 || function.blocks.len() > MAX_BLOCKS {
        return false;
    }
    let Some(candidate) = find_candidate(function) else {
        return false;
    };
    apply_unswitch(function, candidate);
    true
}

fn find_candidate(function: &MirFunction) -> Option<Candidate> {
    let n = function.blocks.len();
    let (reachable, preds, order) = compute_cfg(function);
    let doms = compute_dominators(&reachable, &preds, &order);

    let mut unwind_targets = HashSet::new();
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = *inst {
                unwind_targets.insert(unwind);
            }
        }
    }

    // Collect natural loops keyed by their header.
    let mut back_edges: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for (tail, block) in function.blocks.iter().enumerate() {
        if !reachable[tail] {
            continue;
        }
        if let Some(term) = &block.terminator {
            for target in term.successors() {
                if target < n && dominates(&doms, target, tail) {
                    back_edges.entry(target).or_default().push(tail);
                }
            }
        }
    }
    if back_edges.is_empty() {
        return None;
    }

    let mut headers: Vec<BlockId> = back_edges.keys().copied().collect();
    headers.sort_unstable();

    let mut loops: Vec<(BlockId, HashSet<BlockId>)> = Vec::new();
    for &header in &headers {
        let mut body = HashSet::new();
        body.insert(header);
        let mut worklist = Vec::new();
        for &tail in &back_edges[&header] {
            if body.insert(tail) {
                worklist.push(tail);
            }
        }
        while let Some(b) = worklist.pop() {
            for &pred in &preds[b] {
                if reachable[pred] && body.insert(pred) {
                    worklist.push(pred);
                }
            }
        }
        loops.push((header, body));
    }

    // Map every SSA value to its defining block (and instruction index if any).
    let mut value_def_block: HashMap<ValueId, BlockId> = HashMap::new();
    let mut value_def_inst: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
    for (b, block) in function.blocks.iter().enumerate() {
        for &param in &block.params {
            value_def_block.insert(param, b);
        }
        for (idx, inst) in block.instructions.iter().enumerate() {
            if let Some(dst) = inst.destination() {
                value_def_block.insert(dst, b);
                value_def_inst.insert(dst, (b, idx));
            }
        }
    }

    let all_headers: HashSet<BlockId> = headers.iter().copied().collect();

    for (header, loop_blocks) in loops {
        // Only consider innermost loops.
        if loop_blocks
            .iter()
            .any(|&b| b != header && all_headers.contains(&b))
        {
            continue;
        }

        // Header must have no block parameters and no unwind entries in the loop.
        if !function.blocks[header].params.is_empty()
            || loop_blocks.iter().any(|b| unwind_targets.contains(b))
        {
            continue;
        }

        // Single-entry natural loop: every block except header has only in-loop predecessors.
        let single_entry = loop_blocks.iter().all(|&b| {
            b == header
                || preds[b]
                    .iter()
                    .all(|&p| !reachable[p] || loop_blocks.contains(&p))
        });
        if !single_entry {
            continue;
        }

        // Require a single preheader block strictly before `header` ending in an
        // unconditional jump to `header` with no arguments.
        let outside_preds: Vec<BlockId> = preds[header]
            .iter()
            .copied()
            .filter(|&p| reachable[p] && !loop_blocks.contains(&p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader = outside_preds[0];
        if preheader >= header {
            continue;
        }
        if !matches!(
            &function.blocks[preheader].terminator,
            Some(Terminator::Jump { target, args }) if *target == header && args.is_empty()
        ) {
            continue;
        }

        // Check instruction budget and forbidden instructions/terminators.
        let mut inst_count = 0usize;
        let mut safe = true;
        let mut written_locals = HashSet::new();
        let mut loop_defs = HashSet::new();
        for &b in &loop_blocks {
            let block = &function.blocks[b];
            inst_count += block.instructions.len();
            if inst_count > MAX_LOOP_INSTRUCTIONS {
                safe = false;
                break;
            }
            for &param in &block.params {
                loop_defs.insert(param);
            }
            for inst in &block.instructions {
                if is_forbidden_inst(inst) {
                    safe = false;
                    break;
                }
                if let Some(dst) = inst.destination() {
                    loop_defs.insert(dst);
                }
                match *inst {
                    MirInst::LocalSet { local, .. } | MirInst::FieldSet { local, .. } => {
                        written_locals.insert(local);
                    }
                    _ => {}
                }
            }
            if !safe {
                break;
            }
            if matches!(block.terminator, Some(Terminator::Propagate)) {
                safe = false;
                break;
            }
        }
        if !safe {
            continue;
        }

        // Ensure no SSA value defined inside the loop is directly used outside the loop.
        let mut escapes = false;
        for (b, block) in function.blocks.iter().enumerate() {
            if loop_blocks.contains(&b) {
                continue;
            }
            for inst in &block.instructions {
                inst_uses(inst, &mut |v| {
                    if loop_defs.contains(&v) {
                        escapes = true;
                    }
                });
            }
            if let Some(term) = &block.terminator {
                terminator_uses(term, &mut |v| {
                    if loop_defs.contains(&v) {
                        escapes = true;
                    }
                });
            }
            if escapes {
                break;
            }
        }
        if escapes {
            continue;
        }

        let mut sorted_blocks: Vec<BlockId> = loop_blocks.iter().copied().collect();
        sorted_blocks.sort_unstable();

        // Find a loop-invariant branch inside the loop (excluding the header).
        for &b in &sorted_blocks {
            if b == header {
                continue;
            }
            let Some(Terminator::Branch {
                condition,
                then_target,
                else_target,
                ..
            }) = function.blocks[b].terminator
            else {
                continue;
            };
            if then_target == else_target {
                continue;
            }
            // Skip trivial constant conditions; `simplify` folds them without cloning.
            if let Some(&(def_b, def_idx)) = value_def_inst.get(&condition) {
                if matches!(
                    function.blocks[def_b].instructions[def_idx],
                    MirInst::Const { .. }
                ) {
                    continue;
                }
            }

            let mut hoist_insts = Vec::new();
            let mut visited = HashSet::new();
            if collect_invariant_expr(
                function,
                condition,
                preheader,
                &doms,
                &loop_blocks,
                &written_locals,
                &value_def_block,
                &value_def_inst,
                &mut visited,
                &mut hoist_insts,
            ) {
                return Some(Candidate {
                    header,
                    preheader,
                    sorted_blocks,
                    branch_block: b,
                    condition,
                    hoist_insts,
                });
            }
        }
    }

    None
}

fn is_forbidden_inst(inst: &MirInst) -> bool {
    is_effect_inst(inst)
        || matches!(
            inst,
            MirInst::BufferAlloc { .. } | MirInst::BufferFree { .. }
        )
}

#[allow(clippy::too_many_arguments)]
fn collect_invariant_expr(
    function: &MirFunction,
    value: ValueId,
    preheader: BlockId,
    doms: &[Vec<u64>],
    loop_blocks: &HashSet<BlockId>,
    written_locals: &HashSet<LocalId>,
    value_def_block: &HashMap<ValueId, BlockId>,
    value_def_inst: &HashMap<ValueId, (BlockId, usize)>,
    visited: &mut HashSet<ValueId>,
    hoist_insts: &mut Vec<(BlockId, usize)>,
) -> bool {
    let Some(&def_b) = value_def_block.get(&value) else {
        return false;
    };
    if !loop_blocks.contains(&def_b) {
        return dominates(doms, def_b, preheader);
    }
    if !visited.insert(value) {
        return true;
    }
    if hoist_insts.len() >= MAX_HOIST_INSTRUCTIONS {
        return false;
    }
    let Some(&(b, idx)) = value_def_inst.get(&value) else {
        // Defined as a block parameter of a block inside the loop.
        return false;
    };
    let inst = &function.blocks[b].instructions[idx];
    let ok = match *inst {
        MirInst::Const { .. } | MirInst::FloatConst { .. } => true,
        MirInst::LocalGet { local, .. } => {
            !written_locals.contains(&local) && is_scalar(function.locals[local])
        }
        MirInst::Unary { value: operand, .. } => collect_invariant_expr(
            function,
            operand,
            preheader,
            doms,
            loop_blocks,
            written_locals,
            value_def_block,
            value_def_inst,
            visited,
            hoist_insts,
        ),
        MirInst::Binary {
            op, left, right, ..
        } if !matches!(op, BinOp::Div | BinOp::Rem) => {
            collect_invariant_expr(
                function,
                left,
                preheader,
                doms,
                loop_blocks,
                written_locals,
                value_def_block,
                value_def_inst,
                visited,
                hoist_insts,
            ) && collect_invariant_expr(
                function,
                right,
                preheader,
                doms,
                loop_blocks,
                written_locals,
                value_def_block,
                value_def_inst,
                visited,
                hoist_insts,
            )
        }
        _ => false,
    };
    if !ok || hoist_insts.len() >= MAX_HOIST_INSTRUCTIONS {
        return false;
    }
    hoist_insts.push((b, idx));
    true
}

fn apply_unswitch(function: &mut MirFunction, candidate: Candidate) {
    let Candidate {
        header,
        preheader,
        sorted_blocks,
        branch_block,
        condition,
        hoist_insts,
    } = candidate;

    // 1. Hoist pure loop-invariant condition instructions into `preheader`.
    let mut hoist_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut hoisted = Vec::with_capacity(hoist_insts.len());
    for (b, idx) in hoist_insts {
        let mut copy = function.blocks[b].instructions[idx].clone();
        for_each_use(&mut copy, &mut |v| {
            if let Some(&mapped) = hoist_map.get(v) {
                *v = mapped;
            }
        });
        for_each_destination(&mut copy, &mut |v| {
            let new_val = function.values.len();
            function.values.push(function.values[*v]);
            hoist_map.insert(*v, new_val);
            *v = new_val;
        });
        hoisted.push(copy);
    }
    let preheader_cond = hoist_map.get(&condition).copied().unwrap_or(condition);
    function.blocks[preheader].instructions.extend(hoisted);

    // 2. Build the cloned `else` copy of the loop, to be spliced right after
    //    the last block of the original loop so block-index order is preserved.
    let insert_at = *sorted_blocks.last().unwrap() + 1;
    let shift = sorted_blocks.len();

    let mut block_map: HashMap<BlockId, BlockId> = HashMap::with_capacity(sorted_blocks.len());
    for (i, &b) in sorted_blocks.iter().enumerate() {
        block_map.insert(b, insert_at + i);
    }

    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for &b in &sorted_blocks {
        for &param in &function.blocks[b].params {
            let new_val = function.values.len();
            function.values.push(function.values[param]);
            val_map.insert(param, new_val);
        }
        for inst in &function.blocks[b].instructions {
            if let Some(dst) = inst.destination() {
                let new_val = function.values.len();
                function.values.push(function.values[dst]);
                val_map.insert(dst, new_val);
            }
        }
    }

    let mut else_blocks = Vec::with_capacity(sorted_blocks.len());
    for &b in &sorted_blocks {
        let mut copy = function.blocks[b].clone();
        for param in &mut copy.params {
            *param = val_map[param];
        }
        for inst in &mut copy.instructions {
            for_each_destination(inst, &mut |v| *v = val_map[v]);
            for_each_use(inst, &mut |v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
        }
        if b == branch_block {
            if let Some(Terminator::Branch {
                else_target,
                else_args,
                ..
            }) = copy.terminator.take()
            {
                copy.terminator = Some(Terminator::Jump {
                    target: else_target,
                    args: else_args,
                });
            }
        }
        if let Some(term) = &mut copy.terminator {
            for_each_terminator_value(term, &mut |v| {
                if let Some(&mapped) = val_map.get(v) {
                    *v = mapped;
                }
            });
            for_each_target(term, &mut |target| {
                if let Some(&mapped) = block_map.get(target) {
                    *target = mapped;
                } else if *target >= insert_at {
                    *target += shift;
                }
            });
        }
        else_blocks.push(copy);
    }

    // 3. Specialize the original loop as the `then` copy.
    if let Some(Terminator::Branch {
        then_target,
        then_args,
        ..
    }) = function.blocks[branch_block].terminator.take()
    {
        function.blocks[branch_block].terminator = Some(Terminator::Jump {
            target: then_target,
            args: then_args,
        });
    }

    // 4. Shift all existing block targets >= `insert_at`.
    for block in &mut function.blocks {
        for inst in &mut block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                if *unwind >= insert_at {
                    *unwind += shift;
                }
            }
        }
        if let Some(term) = &mut block.terminator {
            for_each_target(term, &mut |target| {
                if *target >= insert_at {
                    *target += shift;
                }
            });
        }
    }

    // 5. Splice `else_blocks` into the function and wire `preheader`.
    function.blocks.splice(insert_at..insert_at, else_blocks);
    let else_header = block_map[&header];
    function.blocks[preheader].terminator = Some(Terminator::Branch {
        condition: preheader_cond,
        then_target: header,
        then_args: Vec::new(),
        else_target: else_header,
        else_args: Vec::new(),
    });
}
