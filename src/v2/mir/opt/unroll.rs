//! Expand small, fixed-trip, straight-line numeric loops. Every trip keeps
//! its original local reads and writes in source order. Only the induction
//! variable becomes a literal, and the final value is written back for while.
use super::{
    for_each_destination, for_each_use, inst_uses, is_scalar, modular, MirFunction, MirInst,
    Terminator,
};
use crate::v2::mir::{affine, loops};
use std::collections::{HashMap, HashSet};

const MAX_TRIPS: i64 = 16;
const MAX_INSTRUCTIONS: usize = 160;

pub(super) fn small_loops(f: &mut MirFunction) {
    if !f.blocks.iter().any(|block| loops::header(block).is_some()) {
        return;
    }
    let mut constants = HashMap::new();
    let mut preds = vec![Vec::new(); f.blocks.len()];
    for (id, block) in f.blocks.iter().enumerate() {
        for inst in &block.instructions {
            match *inst {
                MirInst::Const { dst, value } => {
                    constants.insert(dst, value);
                }
                // Unwind targets are additional entrances to a region.
                MirInst::HandlerEnter { unwind, .. } => preds[unwind].push(id),
                _ => {}
            }
        }
        if let Some(term) = &block.terminator {
            for next in term.successors() {
                preds[next].push(id);
            }
        }
    }
    let mut budget = MAX_INSTRUCTIONS;
    for header in 1..f.blocks.len() {
        let Some((index, guard)) = loops::header(&f.blocks[header]) else {
            continue;
        };
        let body = guard.body;
        let Some(Terminator::Branch {
            else_target: exit,
            else_args,
            then_args,
            ..
        }) = &f.blocks[header].terminator
        else {
            continue;
        };
        let exit = *exit;
        if !then_args.is_empty()
            || !else_args.is_empty()
            || body <= header
            || exit <= body
            || preds[body] != [header]
            || !loops::increments(&f.blocks[body], index)
            || !matches!(f.blocks[body].terminator, Some(Terminator::Jump { target, .. }) if target == header)
        {
            continue;
        }
        let &[entry, back] = preds[header].as_slice() else {
            continue;
        };
        if entry >= header
            || back != body
            || !matches!(f.blocks[entry].terminator, Some(Terminator::Jump {target, ..}) if target == header)
        {
            continue;
        }
        let Some(&MirInst::LocalSet { local, value }) = f.blocks[entry].instructions.last() else {
            continue;
        };
        let (Some(&start), Some(&end)) = (constants.get(&value), constants.get(&guard.end)) else {
            continue;
        };
        let Some(trips) = end
            .checked_sub(start)
            .filter(|n| (1..=MAX_TRIPS).contains(n))
        else {
            continue;
        };
        let instructions = &f.blocks[body].instructions;
        let core = &instructions[..instructions.len() - 4];
        let cost = core.len() * trips as usize + 1;
        if local != index
            || cost > budget
            || !core.iter().all(|inst| match *inst {
                MirInst::Const { .. }
                | MirInst::FloatConst { .. }
                | MirInst::Unary { .. }
                | MirInst::Binary { .. } => true,
                MirInst::LocalGet { local, .. } => is_scalar(f.locals[local]),
                MirInst::LocalSet { local, .. } => local != index && is_scalar(f.locals[local]),
                _ => false,
            })
        {
            continue;
        }
        // No snapshot of the condition or the counter read in the header
        // may be needed on each trip. All body temporaries are private.
        let header_values: HashSet<_> = f.blocks[header]
            .instructions
            .iter()
            .filter_map(MirInst::destination)
            .collect();
        let mut uses_header = false;
        for inst in core {
            inst_uses(inst, &mut |id| uses_header |= header_values.contains(&id));
        }
        if uses_header || affine::region_defs_are_used_outside(f, header, &[body]) {
            continue;
        }

        budget -= cost;
        let composed = if budget >= modular::COST {
            modular::compose(core, index, start..end, &constants)
        } else {
            None
        };
        let mut expanded = Vec::with_capacity(cost);
        let mut rename = HashMap::new();
        for i in start..end {
            rename.clear();
            for inst in core {
                let mut copy = match *inst {
                    MirInst::LocalGet { dst, local } if local == index => {
                        MirInst::Const { dst, value: i }
                    }
                    _ => inst.clone(),
                };
                for_each_use(&mut copy, &mut |v| {
                    if let Some(&new) = rename.get(v) {
                        *v = new;
                    }
                });
                for_each_destination(&mut copy, &mut |v| {
                    let new = f.values.len();
                    f.values.push(f.values[*v]);
                    rename.insert(*v, new);
                    *v = new;
                });
                expanded.push(copy);
            }
        }
        expanded.push(MirInst::LocalSet {
            local: index,
            value: guard.end,
        });
        f.blocks[body].instructions = expanded;
        f.blocks[header].terminator = Some(Terminator::Jump {
            target: body,
            args: vec![],
        });
        f.blocks[body].terminator = Some(Terminator::Jump {
            target: exit,
            args: vec![],
        });
        if let Some(composed) = composed {
            budget -= modular::COST;
            composed.emit(f, entry, header, body, exit);
        }
    }
}
