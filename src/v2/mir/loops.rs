//! Prove 0 <= i < end for reads dominated by a counted loop's true edge.
//! The bound is an SSA value. A source name can denote a different length
//! after reassignment, so names are never used to establish equality.
use super::cfg::{compute_cfg, compute_dominators, dominates, MAX_BLOCKS};
use super::{BinOp, HashMap, MirFunction, MirInst, Type, ValueId};
use crate::v2::mir::{BlockId, LocalId, MirBlock, Terminator};

pub(in crate::v2) struct Guard {
    pub(in crate::v2) body: BlockId,
    pub(in crate::v2) end: ValueId,
}

pub(in crate::v2) fn header(block: &MirBlock) -> Option<(LocalId, Guard)> {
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
        .then_some((
            *local,
            Guard {
                body: *then_target,
                end: *right,
            },
        ))
}

pub(in crate::v2) fn increments(block: &MirBlock, index: LocalId) -> bool {
    matches!(block.instructions.as_slice(),
        [.., MirInst::LocalGet { local, dst: old },
         MirInst::Const { dst: one, value: 1 },
         MirInst::Binary { dst: next, op: BinOp::Add, left, right },
         MirInst::LocalSet { local: store, value }]
        if *local == index && *store == index && left == old && right == one && value == next)
}

pub fn limits(f: &MirFunction, constants: &HashMap<ValueId, i64>) -> HashMap<ValueId, ValueId> {
    let mut result = HashMap::new();
    if f.blocks.len() > MAX_BLOCKS || !f.blocks.iter().any(|b| header(b).is_some()) {
        return result;
    }
    let mut writes = vec![0; f.locals.len()];
    for inst in f.blocks.iter().flat_map(|b| &b.instructions) {
        if let MirInst::LocalSet { local, .. } = *inst {
            writes[local] += 1;
        }
    }
    let (reachable, preds, order) = compute_cfg(f);
    let doms = compute_dominators(&reachable, &preds, &order);
    let mut guards = HashMap::new();
    for (id, block) in f.blocks.iter().enumerate().skip(1) {
        let Some((index, guard)) = header(block) else {
            continue;
        };
        if f.locals[index] != Type::I64
            || writes[index] != 2
            || guard.body == 0
            || preds[guard.body] != [id]
        {
            continue;
        }
        let &[a, b] = preds[id].as_slice() else {
            continue;
        };
        let (entry, back) = if dominates(&doms, guard.body, a) {
            (b, a)
        } else {
            (a, b)
        };
        if !dominates(&doms, guard.body, back) || dominates(&doms, guard.body, entry)
            || ![entry,back].iter().all(|&p|
                matches!(f.blocks[p].terminator, Some(Terminator::Jump { target, .. }) if target == id))
        {
            continue;
        }
        let Some(&MirInst::LocalSet { local, value }) = f.blocks[entry].instructions.last() else {
            continue;
        };
        // The only writes are initialization immediately before entering and
        // an increment immediately before returning to the test. On that
        // edge i < end <= MAX, so i + 1 cannot wrap. No read after the
        // increment can stay in the guarded region without retesting.
        if local == index
            && constants.get(&value).is_some_and(|&n| n >= 0)
            && increments(&f.blocks[back], index)
        {
            guards.insert(index, guard);
        }
    }
    for (id, block) in f.blocks.iter().enumerate() {
        for inst in &block.instructions {
            if let MirInst::LocalGet { dst, local } = *inst {
                if let Some(guard) = guards.get(&local) {
                    if dominates(&doms, guard.body, id) {
                        result.insert(dst, guard.end);
                    }
                }
            }
        }
    }
    result
}
