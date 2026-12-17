//! Shared control-flow facts for MIR and native lowering. Only explicit MIR
//! terminators add executable edges to the generated function.
use crate::v2::mir::{BlockId, MirFunction};

// Cap the dense dominator table at two MiB.
pub const MAX_BLOCKS: usize = 4096;

pub fn compute_cfg(function: &MirFunction) -> (Vec<bool>, Vec<Vec<BlockId>>, Vec<BlockId>) {
    let n = function.blocks.len();
    let mut reachable = vec![false; n];
    let mut predecessors = vec![Vec::new(); n];
    let mut order = Vec::with_capacity(n);
    // Iterative DFS keeps deeply nested programs off the compiler call stack.
    let mut stack = vec![(0, false)];
    while let Some((block, exiting)) = stack.pop() {
        if exiting {
            order.push(block);
        } else if block < n && !reachable[block] {
            reachable[block] = true;
            stack.push((block, true));
            if let Some(term) = &function.blocks[block].terminator {
                for (target, _) in term.edges() {
                    if target < n {
                        predecessors[target].push(block);
                        if !reachable[target] {
                            stack.push((target, false));
                        }
                    }
                }
            }
        }
    }
    order.reverse();
    (reachable, predecessors, order)
}

fn set_bit(bits: &mut [u64], index: usize) {
    bits[index / 64] |= 1u64 << (index % 64);
}

fn has_bit(bits: &[u64], index: usize) -> bool {
    (bits[index / 64] >> (index % 64)) & 1 != 0
}

pub fn compute_dominators(
    reachable: &[bool],
    predecessors: &[Vec<BlockId>],
    order: &[BlockId],
) -> Vec<Vec<u64>> {
    let n = reachable.len();
    let words = n.div_ceil(64);
    let mut all_reachable = vec![0u64; words];
    for (b, &is_reach) in reachable.iter().enumerate() {
        if is_reach {
            set_bit(&mut all_reachable, b);
        }
    }
    let mut doms = vec![vec![0u64; words]; n];
    if n > 0 && reachable[0] {
        set_bit(&mut doms[0], 0);
    }
    for b in 1..n {
        if reachable[b] {
            doms[b].copy_from_slice(&all_reachable);
        }
    }
    let mut scratch = vec![0u64; words];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let preds = &predecessors[b];
            let Some(&first) = preds.first() else {
                continue;
            };
            scratch.copy_from_slice(&doms[first]);
            for &pred in &preds[1..] {
                for (dst, &src) in scratch.iter_mut().zip(&doms[pred]) {
                    *dst &= src;
                }
            }
            set_bit(&mut scratch, b);
            if scratch != doms[b] {
                doms[b].copy_from_slice(&scratch);
                changed = true;
            }
        }
    }
    doms
}

pub fn dominates(doms: &[Vec<u64>], a: BlockId, b: BlockId) -> bool {
    has_bit(&doms[b], a)
}
