//! Static elimination of effect-handler overhead.
//!
//! A `perform` pays for a runtime handler-stack lookup, a call to a generated
//! dispatch function that compares the frame's site word against every handler
//! site of the operation, and two abort-state checks. Whenever the innermost
//! handler of the performed effect lives in the same function, all of that is
//! statically known: frames pushed by callees are unlinked before those
//! callees return, so within one function the handler stack is exactly the
//! lexically enclosing handles. The passes here exploit that in three steps:
//!
//! 1. small effectful helpers are inlined so their `perform` sites land inside
//!    the caller's `handle` bodies,
//! 2. every `perform` whose innermost handler is provably in the same function
//!    is rewritten to call that handler's arm directly, dropping the lookup
//!    and the site comparison,
//! 3. arms that can only `resume` lose their abort checks, and small ones are
//!    inlined outright so the resumed value never round-trips through the
//!    handler frame,
//! 4. a handler frame whose only remaining uses are its capture slots leaves
//!    the runtime handler stack entirely: the captures move into locals or SSA
//!    values, and a pending abort that belongs to a frame further out skips
//!    straight to the function's propagate path.
//!
//! Every rewrite matches the full generated pattern first; anything
//! unrecognised, and every `perform` that can reach a caller's frame, keeps
//! the general dynamic path.

use super::super::{BlockId, MirFunction, MirInst, MirProgram, Terminator, ValueId};
use super::{
    for_each_local, for_each_target, for_each_terminator_value, for_each_use, for_each_value,
    inline_call, instruction_count, is_effect_inst, is_scalar, terminator_targets,
    EFFECTFUL_INLINE_INSTRUCTION_LIMIT, INLINE_BUDGET, INLINE_ROUNDS,
};
use crate::v2::cranelift_backend::RUNTIME_ERROR_UNHANDLED_EFFECT;
use crate::v2::hir::{Type, FRAME_CAPTURE_BASE, FRAME_SITE_WORD, FRAME_TAG_WORD, FRAME_VALUE_WORD};
use crate::v2::syntax::BinOp;
use std::collections::{HashMap, HashSet, VecDeque};

/// One live handler frame at a program point of one function.
#[derive(Clone, PartialEq)]
struct FrameEntry {
    frame: ValueId,
    effect: usize,
    site: usize,
    enter: BlockId,
}

/// Whole-program facts the per-function rewrites rely on.
pub(super) struct HandlerCtx {
    /// Dispatch symbol of every operation, mapped to its effect id.
    effect_of: HashMap<String, usize>,
    /// Dispatch symbol mapped to the arm symbol of every handler site.
    arms: HashMap<String, HashMap<usize, String>>,
    /// Arm bodies, cloned so rewrites can read them while mutating callers.
    bodies: HashMap<String, MirFunction>,
    /// Whether an arm can only `resume`: no abort, nothing that could raise a
    /// pending abort for an outer frame.
    resumptive: HashMap<String, bool>,
    /// Whether an arm body may be copied into a perform site.
    inlinable: HashMap<String, bool>,
}

/// Every function that can leave a handler abort pending behind: it reaches a
/// `perform`, directly or through a callee. This is the MIR-level image of the
/// HIR `may_abort` analysis, derived from the same edges.
pub(super) fn abort_capable_set(program: &MirProgram) -> HashSet<String> {
    let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut capable = HashSet::new();
    for function in &program.functions {
        let mut callees = Vec::new();
        let mut dispatches = false;
        for block in &function.blocks {
            for inst in &block.instructions {
                match inst {
                    MirInst::Call {
                        function: callee, ..
                    } => callees.push(callee.as_str()),
                    MirInst::EffectDispatch { .. } => dispatches = true,
                    _ => {}
                }
            }
        }
        edges.insert(function.name.as_str(), callees);
        if dispatches {
            capable.insert(function.name.clone());
        }
    }
    loop {
        let mut changed = false;
        for (name, callees) in &edges {
            if capable.contains(*name) {
                continue;
            }
            if callees.iter().any(|callee| capable.contains(*callee)) {
                capable.insert((*name).to_owned());
                changed = true;
            }
        }
        if !changed {
            return capable;
        }
    }
}

/// Small scalar helpers that reach a `perform` or a handler. The pure ones are
/// handled by the main inliner; these are the ones it refuses because of their
/// effect instructions.
pub(super) fn effectful_inline_candidates(
    program: &MirProgram,
    recursive: &HashSet<String>,
) -> HashMap<String, MirFunction> {
    let mut candidates = HashMap::new();
    for function in &program.functions {
        // Generated arms and dispatchers are tied to their handler sites, so
        // only user functions are candidates.
        if function.name == "main"
            || function.name.contains('$')
            || recursive.contains(&function.name)
        {
            continue;
        }
        if function.blocks.is_empty()
            || instruction_count(function) > EFFECTFUL_INLINE_INSTRUCTION_LIMIT
        {
            continue;
        }
        if !function
            .blocks
            .iter()
            .any(|block| block.instructions.iter().any(is_effect_inst))
        {
            continue;
        }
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

/// The abort check a call site performs: `[EffectPending, Const 0, Binary Ne]`
/// followed by a branch. Returns the unwind target and the resume target.
fn abort_check(
    function: &MirFunction,
    block: BlockId,
    call_index: usize,
) -> Option<(BlockId, BlockId)> {
    let block = function.blocks.get(block)?;
    let insts = &block.instructions;
    let index = call_index + 1;
    let MirInst::EffectPending { dst: pending } = insts.get(index)? else {
        return None;
    };
    let MirInst::Const {
        dst: zero,
        value: 0,
    } = insts.get(index + 1)?
    else {
        return None;
    };
    let MirInst::Binary {
        dst: raised,
        op: BinOp::Ne,
        left,
        right,
    } = insts.get(index + 2)?
    else {
        return None;
    };
    if left != pending || right != zero {
        return None;
    }
    let Terminator::Branch {
        condition,
        then_target,
        then_args,
        else_target,
        else_args,
    } = block.terminator.as_ref()?
    else {
        return None;
    };
    if condition != raised || !then_args.is_empty() || !else_args.is_empty() {
        return None;
    }
    Some((*then_target, *else_target))
}

/// Inlines effectful helper bodies. An abort raised inside the copied body must
/// still unwind to the handler the caller had active at the call site, so the
/// copy's `Propagate` epilogue is retargeted to the call site's unwind block.
/// Every path that leaves a pending abort behind now jumps there directly, so
/// the call site's own abort check becomes statically false and is dropped.
pub(super) fn inline_effectful_calls(
    function: &mut MirFunction,
    bodies: &HashMap<String, MirFunction>,
    abort_capable: &HashSet<String>,
) {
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
                if cost > budget {
                    index += 1;
                    continue;
                }
                // A callee that can leave an abort pending needs the caller's
                // unwind target; without the generated check the copy cannot
                // be wired, so the call stays.
                let check = if abort_capable.contains(&callee) {
                    match abort_check(function, block, index) {
                        Some(check) => Some(check),
                        None => {
                            index += 1;
                            continue;
                        }
                    }
                } else {
                    None
                };
                budget -= cost;
                inline_call(
                    function,
                    block,
                    index,
                    body,
                    args,
                    dst,
                    check.map(|(unwind, _)| unwind),
                );
                changed = true;
                if check.is_some() {
                    let continuation = block + 1 + body.blocks.len();
                    let tail = &mut function.blocks[continuation];
                    if matches!(tail.terminator, Some(Terminator::Branch { .. })) {
                        tail.instructions.drain(..3);
                        if let Some(Terminator::Branch {
                            else_target,
                            else_args,
                            ..
                        }) = tail.terminator.take()
                        {
                            tail.terminator = Some(Terminator::Jump {
                                target: else_target,
                                args: else_args,
                            });
                        }
                    }
                }
                break;
            }
            block += 1;
        }
        if !changed {
            break;
        }
    }
}

/// Collects the program-wide facts: which arm implements each dispatch symbol
/// at each handler site, and what each arm can do.
pub(super) fn context(program: &MirProgram, abort_capable: &HashSet<String>) -> HandlerCtx {
    let mut effect_of = HashMap::new();
    for (id, effect) in program.effects.iter().enumerate() {
        for op in &effect.ops {
            effect_of.insert(op.dispatch.clone(), id);
        }
    }
    let mut arms = HashMap::new();
    for function in &program.functions {
        if effect_of.contains_key(&function.name) {
            arms.insert(function.name.clone(), dispatch_sites(function));
        }
    }
    let mut bodies = HashMap::new();
    let mut resumptive = HashMap::new();
    let mut inlinable = HashMap::new();
    for sites in arms.values() {
        for arm in sites.values() {
            if bodies.contains_key(arm) {
                continue;
            }
            let Some(body) = program.functions.iter().find(|f| f.name == *arm) else {
                continue;
            };
            bodies.insert(arm.clone(), body.clone());
            resumptive.insert(arm.clone(), tail_resumptive(body, abort_capable));
            inlinable.insert(arm.clone(), arm_inlinable(body));
        }
    }
    HandlerCtx {
        effect_of,
        arms,
        bodies,
        resumptive,
        inlinable,
    }
}

/// Reads the site numbers and arm symbols out of one generated dispatch
/// function, whose body is a chain of `site word == N` comparisons that call
/// the matching arm.
fn dispatch_sites(dispatcher: &MirFunction) -> HashMap<usize, String> {
    let mut sites = HashMap::new();
    for block in &dispatcher.blocks {
        let Some(Terminator::Branch {
            condition,
            then_target,
            ..
        }) = &block.terminator
        else {
            continue;
        };
        let Some(MirInst::Binary {
            op: BinOp::Eq,
            left,
            right,
            ..
        }) = block
            .instructions
            .iter()
            .find(|inst| inst.destination() == Some(*condition))
        else {
            continue;
        };
        let definition = |value: ValueId| {
            block
                .instructions
                .iter()
                .find(|inst| inst.destination() == Some(value))
        };
        let mut site = None;
        for (word, number) in [(*left, *right), (*right, *left)] {
            if let (Some(word), Some(number)) = (definition(word), definition(number)) {
                if let (MirInst::FrameLoad { offset, .. }, MirInst::Const { value, .. }) =
                    (word, number)
                {
                    if *offset == FRAME_SITE_WORD {
                        site = Some(*value as usize);
                    }
                }
            }
            if site.is_some() {
                break;
            }
        }
        let Some(site) = site else {
            continue;
        };
        let Some(target) = dispatcher.blocks.get(*then_target) else {
            continue;
        };
        let mut calls = target.instructions.iter().filter_map(|inst| match inst {
            MirInst::Call { function, .. } => Some(function.clone()),
            _ => None,
        });
        let (Some(arm), None) = (calls.next(), calls.next()) else {
            continue;
        };
        sites.insert(site, arm);
    }
    sites
}

/// An arm can only `resume` when no path can abort instead, and nothing it
/// calls can leave a pending abort for a frame further out. Then the pending
/// check and the result-tag check around its call are statically decided.
fn tail_resumptive(arm: &MirFunction, abort_capable: &HashSet<String>) -> bool {
    for block in &arm.blocks {
        for inst in &block.instructions {
            match inst {
                MirInst::EffectDispatch { .. } | MirInst::EffectAbort { .. } => return false,
                MirInst::Call { function, .. } if abort_capable.contains(function) => return false,
                MirInst::FrameStore { offset, value, .. } if *offset == FRAME_TAG_WORD => {
                    let zero = block.instructions.iter().any(
                        |inst| matches!(inst, MirInst::Const { dst, value: 0 } if dst == value),
                    );
                    if !zero {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// An arm body may be copied into a perform site when it only moves scalar
/// values and never allocates a handler frame of its own.
fn arm_inlinable(arm: &MirFunction) -> bool {
    arm.params.iter().all(|ty| *ty == Type::I64)
        && is_scalar(arm.return_type)
        && arm.values.iter().all(|ty| is_scalar(*ty))
        && arm.locals.iter().all(|ty| is_scalar(*ty))
        && !arm.blocks.iter().any(|block| {
            block
                .instructions
                .iter()
                .any(|inst| matches!(inst, MirInst::HandlerEnter { .. }))
        })
}

/// Every arm return path ends with the resume protocol: the tag store and the
/// value store immediately before the return, which the inline rewrite drops.
fn resume_pattern_ok(arm: &MirFunction) -> bool {
    for block in &arm.blocks {
        if !matches!(block.terminator, Some(Terminator::Return { .. })) {
            continue;
        }
        let Some(value) = block
            .instructions
            .iter()
            .rposition(|inst| matches!(inst, MirInst::FrameStore { offset, .. } if *offset == FRAME_VALUE_WORD))
        else {
            return false;
        };
        if value == 0
            || !matches!(
                block.instructions[value - 1],
                MirInst::FrameStore { offset, .. } if offset == FRAME_TAG_WORD
            )
        {
            return false;
        }
    }
    true
}

/// How one matched perform site is rewritten.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The arm may abort, so the call keeps its pending and tag checks.
    Direct,
    /// The arm can only resume: the checks go, the frame round-trip stays.
    Resume,
    /// The arm can only resume and is copied into the perform site.
    InlineResume,
}

/// One matched `perform` sequence whose innermost handler is known.
struct PerformSite {
    /// Block holding `EffectFind` and the unhandled-effect test.
    find_block: BlockId,
    dispatch_block: BlockId,
    resumed: BlockId,
    value_block: BlockId,
    /// The lookup result the sequence passes around; replaced by the frame.
    frame: ValueId,
    /// The value the sequence resumes with, defined by a frame load.
    resumed_value: ValueId,
    args: Vec<ValueId>,
    /// The enclosing handler's frame, from its `HandlerEnter`.
    resolved: ValueId,
    arm: String,
    mode: Mode,
}

/// Live handler frames per block, or `None` when any block is reachable with
/// two different frame stacks or an unbalanced exit. Structured code is
/// consistent; the `None` case simply disables the pass for that function.
fn analyze_stacks(function: &MirFunction) -> Option<HashMap<BlockId, Vec<FrameEntry>>> {
    if function.blocks.is_empty() {
        return Some(HashMap::new());
    }
    let mut stacks: HashMap<BlockId, Vec<FrameEntry>> = HashMap::new();
    let mut work = VecDeque::from([(0usize, Vec::new())]);
    while let Some((block_index, stack)) = work.pop_front() {
        if let Some(seen) = stacks.get(&block_index) {
            if *seen != stack {
                return None;
            }
            continue;
        }
        stacks.insert(block_index, stack.clone());
        let block = &function.blocks[block_index];
        let mut current = stack;
        for inst in &block.instructions {
            match inst {
                MirInst::HandlerEnter {
                    dst,
                    effect,
                    site,
                    unwind,
                    ..
                } => {
                    current.push(FrameEntry {
                        frame: *dst,
                        effect: *effect,
                        site: *site,
                        enter: block_index,
                    });
                    if !stacks.contains_key(unwind) {
                        work.push_back((*unwind, current.clone()));
                    }
                }
                MirInst::HandlerExit { frame } => {
                    let top = current.pop()?;
                    if top.frame != *frame {
                        return None;
                    }
                }
                _ => {}
            }
        }
        if let Some(terminator) = &block.terminator {
            let mut targets = Vec::new();
            terminator_targets(terminator, &mut |target| targets.push(target));
            for target in targets {
                if target < function.blocks.len() && !stacks.contains_key(&target) {
                    work.push_back((target, current.clone()));
                }
            }
        }
    }
    Some(stacks)
}

/// Finds the first perform site whose handler frame is statically known.
fn find_site(
    function: &MirFunction,
    ctx: &HandlerCtx,
    stacks: &HashMap<BlockId, Vec<FrameEntry>>,
    budget: usize,
) -> Option<PerformSite> {
    for (dispatch_block, block) in function.blocks.iter().enumerate() {
        // The dispatch block is exactly the lookup call plus the pending
        // abort check, as `check_abort` generates them.
        if block.instructions.len() != 4 {
            continue;
        }
        let (
            MirInst::EffectDispatch {
                frame,
                dispatch,
                args,
            },
            MirInst::EffectPending { dst: pending },
            MirInst::Const {
                dst: zero,
                value: 0,
            },
            MirInst::Binary {
                dst: raised,
                op: BinOp::Ne,
                left,
                right,
            },
        ) = (
            &block.instructions[0],
            &block.instructions[1],
            &block.instructions[2],
            &block.instructions[3],
        )
        else {
            continue;
        };
        if left != pending || right != zero {
            continue;
        }
        let Terminator::Branch {
            condition,
            then_target: _,
            then_args,
            else_target: resumed,
            else_args,
        } = block.terminator.as_ref()?
        else {
            continue;
        };
        if condition != raised || !then_args.is_empty() || !else_args.is_empty() {
            continue;
        }
        // The lookup's zero test sits in the unique predecessor, with the
        // unhandled-effect trap as the other branch.
        let mut predecessors = Vec::new();
        for (index, other) in function.blocks.iter().enumerate() {
            if let Some(terminator) = &other.terminator {
                terminator_targets(terminator, &mut |target| {
                    if target == dispatch_block {
                        predecessors.push(index);
                    }
                });
            }
        }
        if predecessors.len() != 1 {
            continue;
        }
        let find_block = predecessors[0];
        let find_block_ref = &function.blocks[find_block];
        let Terminator::Branch {
            condition: missing,
            then_target: unhandled,
            then_args: unhandled_args,
            else_target: back,
            else_args: back_args,
        } = find_block_ref.terminator.as_ref()?
        else {
            continue;
        };
        if *back != dispatch_block
            || !unhandled_args.is_empty()
            || !back_args.is_empty()
            || *unhandled >= function.blocks.len()
            || !matches!(
                function.blocks[*unhandled].terminator,
                Some(Terminator::RuntimeError {
                    code: RUNTIME_ERROR_UNHANDLED_EFFECT
                })
            )
        {
            continue;
        }
        let find_insts = &find_block_ref.instructions;
        if find_insts.len() < 3 {
            continue;
        }
        let (
            MirInst::EffectFind {
                dst: found,
                effect: effect_id,
            },
            MirInst::Const {
                dst: zero_find,
                value: 0,
            },
            MirInst::Binary {
                dst: missing_test,
                op: BinOp::Eq,
                left: found_left,
                right: zero_find_right,
            },
        ) = (
            &find_insts[find_insts.len() - 3],
            &find_insts[find_insts.len() - 2],
            &find_insts[find_insts.len() - 1],
        )
        else {
            continue;
        };
        if found != frame
            || missing != missing_test
            || found_left != found
            || zero_find_right != zero_find
        {
            continue;
        }
        // The tag check that decides between an aborting and a resuming arm.
        let resumed_block = &function.blocks[*resumed];
        if resumed_block.instructions.len() != 3 {
            continue;
        }
        let (
            MirInst::FrameLoad {
                dst: tag,
                frame: tag_frame,
                offset: FRAME_TAG_WORD,
            },
            MirInst::Const {
                dst: zero_tag,
                value: 0,
            },
            MirInst::Binary {
                dst: aborting,
                op: BinOp::Ne,
                left: tag_left,
                right: zero_tag_right,
            },
        ) = (
            &resumed_block.instructions[0],
            &resumed_block.instructions[1],
            &resumed_block.instructions[2],
        )
        else {
            continue;
        };
        if tag_frame != frame || tag_left != tag || zero_tag_right != zero_tag {
            continue;
        }
        let Terminator::Branch {
            condition: aborting_test,
            then_target: _,
            then_args: abort_args,
            else_target: value_block,
            else_args: value_args,
        } = resumed_block.terminator.as_ref()?
        else {
            continue;
        };
        if aborting_test != aborting
            || !abort_args.is_empty()
            || !value_args.is_empty()
            || *value_block <= dispatch_block
        {
            continue;
        }
        let value_block_ref = &function.blocks[*value_block];
        if !value_block_ref.params.is_empty() || value_block_ref.instructions.is_empty() {
            continue;
        }
        let MirInst::FrameLoad {
            dst: resumed_value,
            frame: value_frame,
            offset: FRAME_VALUE_WORD,
        } = &value_block_ref.instructions[0]
        else {
            continue;
        };
        if value_frame != frame {
            continue;
        }
        if !args
            .iter()
            .all(|arg| function.values.get(*arg) == Some(&Type::I64))
        {
            continue;
        }
        // Resolve the innermost frame of this effect that is live here.
        let Some(effect) = ctx.effect_of.get(dispatch) else {
            continue;
        };
        if effect_id != effect {
            continue;
        }
        let Some(stack) = stacks.get(&dispatch_block) else {
            continue;
        };
        let Some(entry) = stack.iter().rev().find(|entry| entry.effect == *effect) else {
            continue;
        };
        if entry.enter >= dispatch_block {
            continue;
        }
        let Some(arm) = ctx
            .arms
            .get(dispatch)
            .and_then(|sites| sites.get(&entry.site))
        else {
            continue;
        };
        let Some(body) = ctx.bodies.get(arm) else {
            continue;
        };
        // The arm's frame word plus one parameter per operation argument, all
        // bound by the entry block's parameters.
        if body.params.len() != args.len() + 1
            || body.blocks.first().map(|entry| entry.params.len()) != Some(body.params.len())
        {
            continue;
        }
        let resumptive = ctx.resumptive.get(arm).copied().unwrap_or(false);
        let mode = if !resumptive {
            Mode::Direct
        } else if ctx.inlinable.get(arm).copied().unwrap_or(false)
            && instruction_count(body) <= budget
            && resume_pattern_ok(body)
        {
            Mode::InlineResume
        } else {
            Mode::Resume
        };
        return Some(PerformSite {
            find_block,
            dispatch_block,
            resumed: *resumed,
            value_block: *value_block,
            frame: *frame,
            resumed_value: *resumed_value,
            args: args.clone(),
            resolved: entry.frame,
            arm: arm.clone(),
            mode,
        });
    }
    None
}

fn push_value(function: &mut MirFunction, ty: Type) -> ValueId {
    function.values.push(ty);
    function.values.len() - 1
}

/// Replaces every use of one value with another. The lookup result of a
/// matched perform is only used inside its own sequence, so the lookup itself
/// can go once its consumers read the resolved frame instead.
fn retarget(function: &mut MirFunction, from: ValueId, to: ValueId) {
    for block in &mut function.blocks {
        for inst in &mut block.instructions {
            for_each_use(inst, &mut |value| {
                if *value == from {
                    *value = to;
                }
            });
        }
        if let Some(terminator) = &mut block.terminator {
            for_each_terminator_value(terminator, &mut |value| {
                if *value == from {
                    *value = to;
                }
            });
        }
    }
}

/// Rewrites every perform site whose handler frame is statically known. Each
/// application removes exactly one dispatch call, so the scan converges.
pub(super) fn rewrite_performs(function: &mut MirFunction, ctx: &HandlerCtx) {
    let dispatches: usize = function
        .blocks
        .iter()
        .map(|block| {
            block
                .instructions
                .iter()
                .filter(|inst| matches!(inst, MirInst::EffectDispatch { .. }))
                .count()
        })
        .sum();
    if dispatches == 0 {
        return;
    }
    let mut budget = INLINE_BUDGET;
    for _ in 0..dispatches {
        let Some(stacks) = analyze_stacks(function) else {
            return;
        };
        let Some(site) = find_site(function, ctx, &stacks, budget) else {
            return;
        };
        apply(function, &site, ctx, &mut budget);
    }
}

fn apply(function: &mut MirFunction, site: &PerformSite, ctx: &HandlerCtx, budget: &mut usize) {
    let arm_args = || {
        let mut args = Vec::with_capacity(site.args.len() + 1);
        args.push(site.resolved);
        args.extend(site.args.iter().copied());
        args
    };
    retarget(function, site.frame, site.resolved);
    // The resolved frame is never null, so the unhandled-effect test is dead.
    {
        let block = &mut function.blocks[site.find_block];
        block.instructions.pop();
        block.instructions.pop();
        block.instructions.pop();
        block.terminator = Some(Terminator::Jump {
            target: site.dispatch_block,
            args: Vec::new(),
        });
    }
    match site.mode {
        Mode::Direct => {
            let unit = push_value(function, Type::Unit);
            let block = &mut function.blocks[site.dispatch_block];
            block.instructions[0] = MirInst::Call {
                dst: unit,
                function: site.arm.clone(),
                args: arm_args(),
            };
        }
        Mode::Resume => {
            let unit = push_value(function, Type::Unit);
            let block = &mut function.blocks[site.dispatch_block];
            block.instructions[0] = MirInst::Call {
                dst: unit,
                function: site.arm.clone(),
                args: arm_args(),
            };
            // The arm can only resume, so no abort is ever pending and the
            // frame tag is always zero.
            block.instructions.drain(1..4);
            block.terminator = Some(Terminator::Jump {
                target: site.resumed,
                args: Vec::new(),
            });
            let resumed = &mut function.blocks[site.resumed];
            resumed.instructions.clear();
            resumed.terminator = Some(Terminator::Jump {
                target: site.value_block,
                args: Vec::new(),
            });
        }
        Mode::InlineResume => {
            let arm = ctx
                .bodies
                .get(&site.arm)
                .expect("find_site verified the body");
            let copies = arm.blocks.len();
            let entry = site.dispatch_block + 1;
            let value_block = site.value_block + copies;
            let mut values = Vec::with_capacity(arm.values.len());
            for ty in &arm.values {
                values.push(push_value(function, *ty));
            }
            let mut locals = Vec::with_capacity(arm.locals.len());
            for ty in &arm.locals {
                function.locals.push(*ty);
                locals.push(function.locals.len() - 1);
            }
            // Every copied return path publishes its resume value by jumping
            // to the value block instead of storing it through the frame.
            // Each frame read follows the write of the same perform, so the
            // dropped stores are unobservable.
            let mut copies_blocks = Vec::with_capacity(copies);
            for arm_block in &arm.blocks {
                let mut copy = arm_block.clone();
                for param in &mut copy.params {
                    *param = values[*param];
                }
                for inst in &mut copy.instructions {
                    for_each_value(inst, &mut |value| *value = values[*value]);
                    for_each_local(inst, &mut |local| *local = locals[*local]);
                }
                if let Some(Terminator::Return { .. }) = copy.terminator {
                    let index = copy
                        .instructions
                        .iter()
                        .rposition(|inst| {
                            matches!(inst, MirInst::FrameStore { offset, .. } if *offset == FRAME_VALUE_WORD)
                        })
                        .expect("find_site verified the resume pattern");
                    let value = match &copy.instructions[index] {
                        MirInst::FrameStore { value, .. } => *value,
                        _ => unreachable!("rposition matched a frame store"),
                    };
                    copy.instructions.remove(index);
                    copy.instructions.remove(index - 1);
                    copy.terminator = Some(Terminator::Jump {
                        target: value_block,
                        args: vec![value],
                    });
                } else if let Some(terminator) = copy.terminator.as_mut() {
                    for_each_target(terminator, &mut |target| *target += entry);
                    for_each_terminator_value(terminator, &mut |value| *value = values[*value]);
                }
                copies_blocks.push(copy);
            }
            // The copy keeps no parameter for the frame: its uses point at
            // the resolved frame directly, so every remaining read of the
            // frame is visible to later passes without a block parameter
            // hiding it. An arm's other blocks never pass the frame through
            // block arguments, because it is defined at the arm's entry.
            let frame_value = copies_blocks[0].params[0];
            copies_blocks[0].params.remove(0);
            // Blocks after the splice point move, including the unwind targets
            // that handler entries record outside their terminators.
            for block in &mut function.blocks {
                if let Some(terminator) = block.terminator.as_mut() {
                    for_each_target(terminator, &mut |target| {
                        if *target > site.dispatch_block {
                            *target += copies;
                        }
                    });
                }
                for inst in &mut block.instructions {
                    if let MirInst::HandlerEnter { unwind, .. } = inst {
                        if *unwind > site.dispatch_block {
                            *unwind += copies;
                        }
                    }
                }
            }
            let dispatch = &mut function.blocks[site.dispatch_block];
            dispatch.instructions.clear();
            dispatch.terminator = Some(Terminator::Jump {
                target: entry,
                args: site.args.clone(),
            });
            function.blocks.splice(entry..entry, copies_blocks);
            retarget(function, frame_value, site.resolved);
            let value = &mut function.blocks[value_block];
            value.instructions.remove(0);
            value.params.push(site.resumed_value);
            *budget -= instruction_count(arm);
        }
    }
}

/// Effects each function can still dispatch dynamically: the effects of its
/// own unresolved `perform` sites plus everything its callees can reach.
/// A handler frame may only leave the runtime handler stack while no dispatch
/// of its effect can run, so an unresolved `perform` anywhere in a function's
/// call closure keeps every frame of that effect alive in that function.
pub(super) fn dynamic_effect_sets(
    program: &MirProgram,
    ctx: &HandlerCtx,
) -> HashMap<String, HashSet<usize>> {
    let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut direct: HashMap<&str, HashSet<usize>> = HashMap::new();
    for function in &program.functions {
        let mut callees = Vec::new();
        let mut effects = HashSet::new();
        for block in &function.blocks {
            for inst in &block.instructions {
                match inst {
                    MirInst::Call {
                        function: callee, ..
                    } => callees.push(callee.as_str()),
                    MirInst::EffectDispatch { dispatch, .. } => {
                        if let Some(effect) = ctx.effect_of.get(dispatch) {
                            effects.insert(*effect);
                        }
                    }
                    _ => {}
                }
            }
        }
        edges.insert(function.name.as_str(), callees);
        direct.insert(function.name.as_str(), effects);
    }
    let mut closed = HashMap::new();
    for name in edges.keys() {
        let mut effects = direct[name].clone();
        let mut seen = HashSet::new();
        let mut stack: Vec<&str> = edges[name].clone();
        while let Some(callee) = stack.pop() {
            if !seen.insert(callee) {
                continue;
            }
            if let Some(more) = direct.get(callee) {
                effects.extend(more.iter().copied());
            }
            if let Some(next) = edges.get(callee) {
                stack.extend(next.iter().copied());
            }
        }
        closed.insert((*name).to_owned(), effects);
    }
    closed
}

/// One handler frame whose whole lifetime is statically known.
struct ElidableFrame {
    /// Block and instruction index of the `HandlerEnter`.
    block: BlockId,
    index: usize,
    frame: ValueId,
    /// Capture operands of the `HandlerEnter`, in slot order.
    captures: Vec<ValueId>,
    unwind: BlockId,
    /// Where the unwind block hands an abort of a frame further out to the
    /// enclosing unwind path.
    propagate: BlockId,
    /// Capture slots the frame's own function writes.
    stored: HashSet<usize>,
}

/// Whether `value` appears anywhere in the instruction's operands.
fn mentions_value(inst: &MirInst, value: ValueId) -> bool {
    let mut found = false;
    for_each_use(&mut inst.clone(), &mut |used| {
        if *used == value {
            found = true;
        }
    });
    found
}

/// The generated shape of one handle's unwind block: the capture write-back
/// pairs, the frame detach, and the `pending == frame` test that decides
/// between claiming the payload and handing the abort outward. Returns the
/// outward target.
fn unwind_shape(function: &MirFunction, frame: ValueId, unwind: BlockId) -> Option<BlockId> {
    let block = function.blocks.get(unwind)?;
    let count = block.instructions.len();
    if count < 3 {
        return None;
    }
    let mut index = 0;
    while index + 3 < count {
        let (
            MirInst::FrameLoad {
                dst,
                frame: loaded,
                offset,
            },
            MirInst::LocalSet { value, .. },
        ) = (&block.instructions[index], &block.instructions[index + 1])
        else {
            return None;
        };
        if loaded != &frame || *offset < FRAME_CAPTURE_BASE || value != dst {
            return None;
        }
        index += 2;
    }
    let (MirInst::HandlerExit { frame: exited }, MirInst::EffectPending { dst: pending }) = (
        &block.instructions[count - 3],
        &block.instructions[count - 2],
    ) else {
        return None;
    };
    if exited != &frame {
        return None;
    }
    let MirInst::Binary {
        dst: compared,
        op: BinOp::Eq,
        left,
        right,
    } = &block.instructions[count - 1]
    else {
        return None;
    };
    if (left != pending || right != &frame) && (left != &frame || right != pending) {
        return None;
    }
    let Terminator::Branch {
        condition,
        then_target: _,
        then_args,
        else_target: propagate,
        else_args,
    } = block.terminator.as_ref()?
    else {
        return None;
    };
    if condition != compared || !then_args.is_empty() || !else_args.is_empty() {
        return None;
    }
    Some(*propagate)
}

/// Finds the first handler frame this function can drop from the runtime
/// handler stack. A frame qualifies when its effect can no longer be
/// dispatched dynamically from here, nothing but capture slots and the frame
/// detach ever reads it, and its unwind block has the generated shape, so a
/// pending abort can only belong to a frame further out.
fn elidable_frame(
    function: &MirFunction,
    dynamic: &HashMap<String, HashSet<usize>>,
) -> Option<ElidableFrame> {
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (index, inst) in block.instructions.iter().enumerate() {
            let MirInst::HandlerEnter {
                dst: frame,
                effect,
                captures,
                unwind,
                ..
            } = inst
            else {
                continue;
            };
            // A dispatch of this effect that is still dynamic could find this
            // frame at run time, and an abort it records must still unwind
            // here, so the frame stays linked.
            if !dynamic
                .get(&function.name)
                .is_some_and(|effects| !effects.contains(effect))
            {
                continue;
            }
            let Some(propagate) = unwind_shape(function, *frame, *unwind) else {
                continue;
            };
            let slots = FRAME_CAPTURE_BASE + captures.len();
            let mut stored = HashSet::new();
            let mut eligible = true;
            'scan: for (other_index, other) in function.blocks.iter().enumerate() {
                for other_inst in &other.instructions {
                    let use_ok = match other_inst {
                        MirInst::FrameLoad {
                            frame: loaded,
                            offset,
                            ..
                        } if loaded == frame => *offset >= FRAME_CAPTURE_BASE && *offset < slots,
                        MirInst::FrameStore {
                            frame: loaded,
                            offset,
                            ..
                        } if loaded == frame => {
                            if *offset >= FRAME_CAPTURE_BASE && *offset < slots {
                                stored.insert(*offset);
                                true
                            } else {
                                false
                            }
                        }
                        MirInst::HandlerExit { frame: exited } if exited == frame => true,
                        // The unwind block's pending comparison; validated by
                        // `unwind_shape`.
                        MirInst::Binary { .. } if other_index == *unwind => true,
                        other if mentions_value(other, *frame) => false,
                        _ => true,
                    };
                    if !use_ok {
                        eligible = false;
                        break 'scan;
                    }
                }
                if let Some(terminator) = &other.terminator {
                    let mut used = false;
                    for_each_terminator_value(&mut { terminator.clone() }, &mut |value| {
                        if *value == *frame {
                            used = true;
                        }
                    });
                    if used {
                        eligible = false;
                        break;
                    }
                }
            }
            if !eligible {
                continue;
            }
            return Some(ElidableFrame {
                block: block_index,
                index,
                frame: *frame,
                captures: captures.clone(),
                unwind: *unwind,
                propagate,
                stored,
            });
        }
    }
    None
}

/// What happens to one instruction that mentions the frame being unlinked.
enum Unlink {
    Keep,
    Drop,
    /// Destination and the local a capture load becomes.
    LocalGet(ValueId, usize),
    /// The local a capture store writes and the value it stores.
    LocalSet(usize, ValueId),
    /// A load of a never-stored slot forwards the captured value instead.
    Forward(ValueId, ValueId),
}

/// Replaces one handler frame with plain local state. The `HandlerEnter`
/// becomes one local write per mutable capture slot; every capture load and
/// store reads and writes that local instead of the frame; the frame detach
/// disappears; and the unwind block, which can only see an abort of a frame
/// further out, hands it straight to the enclosing propagate path.
fn unlink_frame(function: &mut MirFunction, site: &ElidableFrame) {
    let mut cells: HashMap<usize, usize> = HashMap::new();
    let mut inits = Vec::new();
    for (position, capture) in site.captures.iter().enumerate() {
        let slot = FRAME_CAPTURE_BASE + position;
        if !site.stored.contains(&slot) {
            continue;
        }
        let ty = function.values.get(*capture).copied().unwrap_or(Type::I64);
        function.locals.push(ty);
        let local = function.locals.len() - 1;
        cells.insert(slot, local);
        inits.push(MirInst::LocalSet {
            local,
            value: *capture,
        });
    }
    let enter = &mut function.blocks[site.block];
    enter.instructions.remove(site.index);
    let position = enter.instructions.len().min(site.index);
    enter.instructions.splice(position..position, inits);
    let mut forwards: Vec<(ValueId, ValueId)> = Vec::new();
    for block in &mut function.blocks {
        let mut kept = Vec::with_capacity(block.instructions.len());
        for inst in std::mem::take(&mut block.instructions) {
            match unlink_inst(&inst, site.frame, &cells, &site.captures) {
                Unlink::Keep => kept.push(inst),
                Unlink::Drop => {}
                Unlink::LocalGet(dst, local) => {
                    kept.push(MirInst::LocalGet { dst, local });
                }
                Unlink::LocalSet(local, value) => {
                    kept.push(MirInst::LocalSet { local, value });
                }
                Unlink::Forward(dst, capture) => forwards.push((dst, capture)),
            }
        }
        block.instructions = kept;
    }
    let unwind = &mut function.blocks[site.unwind];
    unwind.instructions.clear();
    unwind.terminator = Some(Terminator::Jump {
        target: site.propagate,
        args: Vec::new(),
    });
    for (from, to) in forwards {
        retarget(function, from, to);
    }
}

/// Classifies one instruction against the frame being unlinked.
fn unlink_inst(
    inst: &MirInst,
    frame: ValueId,
    cells: &HashMap<usize, usize>,
    captures: &[ValueId],
) -> Unlink {
    match inst {
        MirInst::FrameLoad {
            dst,
            frame: loaded,
            offset,
        } if loaded == &frame => match cells.get(offset) {
            Some(local) => Unlink::LocalGet(*dst, *local),
            None => match captures.get(*offset - FRAME_CAPTURE_BASE) {
                Some(capture) => Unlink::Forward(*dst, *capture),
                None => Unlink::Keep,
            },
        },
        MirInst::FrameStore {
            frame: loaded,
            offset,
            value,
        } if loaded == &frame => match cells.get(offset) {
            Some(local) => Unlink::LocalSet(*local, *value),
            None => Unlink::Keep,
        },
        MirInst::HandlerExit { frame: exited } if exited == &frame => Unlink::Drop,
        _ => Unlink::Keep,
    }
}

/// Drops every handler frame this function no longer needs on the runtime
/// handler stack. Each application removes exactly one `HandlerEnter`, so the
/// scan converges; frames it cannot prove inert stay fully dynamic.
pub(super) fn elide_frames(function: &mut MirFunction, dynamic: &HashMap<String, HashSet<usize>>) {
    let enters = function
        .blocks
        .iter()
        .map(|block| {
            block
                .instructions
                .iter()
                .filter(|inst| matches!(inst, MirInst::HandlerEnter { .. }))
                .count()
        })
        .sum::<usize>();
    for _ in 0..enters {
        let Some(site) = elidable_frame(function, dynamic) else {
            return;
        };
        unlink_frame(function, &site);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{build_function, validate, MirInst, MirProgram};
    use super::super::optimize;
    use crate::v2::{hir, jit, syntax};
    use std::collections::HashSet;

    /// Lowers a source file without optimizing it, keeping the abortable set
    /// and effect table the real pipeline passes down.
    fn lower(source: &str) -> MirProgram {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let abortable: HashSet<String> = hir
            .functions
            .iter()
            .filter(|function| function.may_abort)
            .map(|function| function.name.clone())
            .collect();
        MirProgram {
            effects: hir.effects.clone(),
            functions: hir
                .functions
                .iter()
                .map(|function| build_function(function, &abortable, &hir.effects, false).unwrap())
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

    /// The unoptimized and optimized programs must agree, at run time, on
    /// every input list.
    fn differential(source: &str, args: &[&str], expected: i64) {
        let mut inputs = Vec::new();
        for arg in args {
            inputs.push((*arg).to_owned());
        }
        let plain = jit::execute_with_args(&lower(source), &inputs).unwrap();
        let fast = jit::execute_with_args(&optimized(source), &inputs).unwrap();
        assert_eq!(plain, expected, "unoptimized");
        assert_eq!(fast, expected, "optimized");
    }

    fn count(program: &MirProgram, name: &str, wanted: impl Fn(&MirInst) -> bool) -> usize {
        program
            .functions
            .iter()
            .find(|function| function.name == name)
            .unwrap()
            .blocks
            .iter()
            .flat_map(|block| block.instructions.iter())
            .filter(|inst| wanted(inst))
            .count()
    }

    #[test]
    fn resolves_performs_to_direct_arm_calls() {
        let source = r#"
            effect Ask {
                op ask(n i64) i64
            }
            fn main() i64 {
                handle { perform Ask::ask(20) } with { Ask::ask(n) => resume(n + 1) }
            }
        "#;
        let program = optimized(source);
        // The lookup, the dispatch call and the abort checks are all gone;
        // the arm arithmetic is inlined into the perform site.
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectFind { .. }
            )),
            0
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectDispatch { .. }
            )),
            0
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::Call { .. }
            )),
            0
        );
        // The frame stores and the frame reload are gone with them, so the
        // resumed value flows straight from the copied arm body.
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::FrameStore { .. } | MirInst::FrameLoad { .. }
            )),
            0
        );
        differential(source, &[], 21);
    }

    #[test]
    fn inlines_effectful_helpers_under_their_handler() {
        let source = r#"
            effect Counter {
                op bump(n i64) i64
            }
            fn add_one() i64 !Counter {
                perform Counter::bump(1)
            }
            fn main() i64 {
                mut total = 0;
                mut i = 0;
                while i < arg(0) {
                    handle {
                        add_one()
                    } with {
                        Counter::bump(n) => { total = total + n; resume(total) }
                    };
                    i = i + 1
                }
                total
            }
        "#;
        let program = optimized(source);
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectFind { .. }
            )),
            0
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectDispatch { .. }
            )),
            0
        );
        for input in ["0", "1", "7", "50"] {
            differential(source, &[input], input.parse::<i64>().unwrap());
        }
    }

    #[test]
    fn keeps_the_general_path_when_no_handler_is_in_scope() {
        // The helper is too large to inline even for the effectful budget, so
        // its perform cannot see the caller's frame statically and must keep
        // the dynamic path.
        let mut source = String::from(
            "effect Ask {\n    op ask(n i64) i64\n}\nfn big(n i64) i64 !Ask {\n    mut a = n;\n",
        );
        for _ in 0..30 {
            source.push_str("    a = a + 1;\n");
        }
        source.push_str(
            "    perform Ask::ask(a)\n}\nfn main() i64 {\n    handle { big(2) } with { Ask::ask(n) => resume(n * 2) }\n}\n",
        );
        let program = optimized(&source);
        assert_eq!(
            count(&program, "big", |inst| matches!(
                inst,
                MirInst::EffectFind { .. }
            )),
            1
        );
        assert_eq!(
            count(&program, "big", |inst| matches!(
                inst,
                MirInst::EffectDispatch { .. }
            )),
            1
        );
        differential(&source, &[], 64);
    }

    #[test]
    fn aborting_arms_keep_their_unwind_path() {
        let source = r#"
            effect Fail {
                op fail(code i64) i64
            }
            fn main() i64 {
                handle {
                    perform Fail::fail(7) + 1000
                } with {
                    Fail::fail(code) => code * 10
                }
            }
        "#;
        let program = optimized(source);
        // The arm aborts, so the tag check and the abort record must survive.
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectAbort { .. }
            )),
            1
        );
        differential(source, &[], 70);
    }

    #[test]
    fn nested_and_shadowing_handlers_stay_correct() {
        let source = r#"
            effect Ask {
                op ask(n i64) i64
            }
            fn main() i64 {
                let outer = handle {
                    let inner = handle {
                        perform Ask::ask(3)
                    } with { Ask::ask(n) => resume(n + 100) };
                    inner + perform Ask::ask(4)
                } with { Ask::ask(n) => resume(n * 1000) };
                outer
            }
        "#;
        differential(source, &[], 4103);
    }

    #[test]
    fn reentrant_recursion_resolves_per_activation() {
        let source = r#"
            effect Ask {
                op ask(n i64) i64
            }
            fn down(n i64) i64 {
                handle {
                    if n == 0 { 0 } else { perform Ask::ask(n) + down(n - 1) }
                } with { Ask::ask(k) => resume(k) }
            }
            fn main() i64 {
                down(arg(0))
            }
        "#;
        for input in ["0", "1", "5", "12"] {
            let n: i64 = input.parse().unwrap();
            differential(source, &[input], n * (n + 1) / 2);
        }
    }

    #[test]
    fn inlining_shifts_later_handler_unwind_targets() {
        // The inlined `pure` call grows the earlier handle's body, so the
        // second handle's unwind block moves; its entry must follow.
        let source = r#"
            effect Ask {
                op ask() i64
            }
            fn pure(x i64) i64 {
                x + 1
            }
            fn main() i64 {
                let a = handle { pure(1) } with { Ask::ask() => resume(4) };
                let b = handle { perform Ask::ask() } with { Ask::ask() => 7 };
                a * 100 + b
            }
        "#;
        differential(source, &[], 207);
    }

    #[test]
    fn stateful_captures_round_trip_through_inlined_arms() {
        let source = r#"
            effect State {
                op get() i64
                op set(value i64) i64
            }
            fn main() i64 {
                mut total = 0;
                let inside = handle {
                    perform State::set(40);
                    perform State::set(perform State::get() + 2);
                    perform State::get()
                } with {
                    State::get() => resume(total),
                    State::set(value) => { total = value; resume(0) }
                };
                inside * 100 + total
            }
        "#;
        differential(source, &[], 4242);
    }

    /// The bench shape: a small helper reaches two operations of a stateful
    /// handler under checked arithmetic, inside a loop whose trip count and
    /// seed are runtime inputs.
    const STATEFUL_LOOP: &str = r#"
        effect State {
            op get() i64
            op set(value i64) i64
        }
        fn step(n, k i64) i64 !State {
            let current = perform State::get();
            perform State::set((current + n) % k)
        }
        fn main() i64 {
            let n = arg(0);
            let seed = arg(1);
            let k = seed % 50 + 50;
            mut total = seed;
            mut i = 0;
            while i < n {
                handle {
                    step(i + 1, k)
                    perform State::get()
                } with {
                    State::get() => resume(total),
                    State::set(value) => { total = value; resume(0) }
                }
                i = i + 1
            }
            total
        }
    "#;

    /// The value the stateful loop prints for `(n, seed)`, computed the way
    /// the independent bench oracle does.
    fn stateful_loop_oracle(n: i64, seed: i64) -> i64 {
        let k = seed % 50 + 50;
        let mut total = seed;
        for i in 0..n {
            total = total.wrapping_add(i + 1) % k;
        }
        total
    }

    #[test]
    fn elides_stateful_handler_frames_entirely() {
        let program = optimized(STATEFUL_LOOP);
        // The helper is inlined, every perform resolves, and the handler
        // frame leaves the runtime stack: no enter, exit, lookup, dispatch,
        // capture round-trip or pending check survives in the caller.
        for wanted in [
            |inst: &MirInst| matches!(inst, MirInst::HandlerEnter { .. }),
            |inst: &MirInst| matches!(inst, MirInst::HandlerExit { .. }),
            |inst: &MirInst| matches!(inst, MirInst::EffectFind { .. }),
            |inst: &MirInst| matches!(inst, MirInst::EffectDispatch { .. }),
            |inst: &MirInst| matches!(inst, MirInst::EffectPending { .. }),
            |inst: &MirInst| matches!(inst, MirInst::FrameLoad { .. }),
            |inst: &MirInst| matches!(inst, MirInst::FrameStore { .. }),
            |inst: &MirInst| matches!(inst, MirInst::Call { .. }),
        ] {
            assert_eq!(count(&program, "main", wanted), 0);
        }
        for (n, seed) in [(0, 7), (1, 7), (5, 12345), (100, 999), (1000, 12345)] {
            differential(
                STATEFUL_LOOP,
                &[&n.to_string(), &seed.to_string()],
                stateful_loop_oracle(n, seed),
            );
        }
    }

    #[test]
    fn aborting_arms_keep_their_frames() {
        let source = r#"
            effect State {
                op get() i64
                op set(value i64) i64
            }
            fn main() i64 {
                mut total = 0;
                let r = handle {
                    perform State::set(arg(0));
                    perform State::get()
                } with {
                    State::get() => resume(total),
                    State::set(value) => { total = value; value }
                };
                r * 10 + total
            }
        "#;
        let program = optimized(source);
        // The set arm updates the captured state and then aborts, so it is
        // called with the frame and the frame must stay linked for the abort
        // to unwind to.
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::HandlerEnter { .. }
            )),
            1
        );
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::EffectAbort { .. }
            )),
            1
        );
        // The abort payload is the handler's value and the write-back still
        // publishes the stored capture.
        differential(source, &["5"], 55);
        differential(source, &["-3"], -33);
    }

    #[test]
    fn dynamic_callees_keep_their_frames() {
        // The helper is too large to inline, so its perform stays dynamic and
        // could find this frame at run time.
        let mut source = String::from(
            "effect State {\n    op get() i64\n    op set(value i64) i64\n}\n\
             fn big(n i64) i64 !State {\n    mut a = n;\n",
        );
        for _ in 0..30 {
            source.push_str("    a = a + 1;\n");
        }
        source.push_str(
            "    perform State::get() + a\n}\n\
             fn main() i64 {\n    mut total = arg(0);\n    \
             handle { big(1) } with {\n        \
             State::get() => resume(total),\n        \
             State::set(value) => { total = value; resume(0) }\n    }\n}\n",
        );
        let program = optimized(&source);
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::HandlerEnter { .. }
            )),
            1
        );
        assert_eq!(
            count(&program, "big", |inst| matches!(
                inst,
                MirInst::EffectFind { .. }
            )),
            1
        );
        // `big` returns its own count plus the resumed state.
        differential(&source, &["9"], 40);
    }

    #[test]
    fn nested_stateful_handles_elide_independently() {
        // Two handles of the same effect capture different mutable bindings.
        // Captures snapshot at entry and write back at exit, so the outer
        // body reads the locals while the arms own the slots.
        let source = r#"
            effect State {
                op get() i64
                op set(value i64) i64
            }
            fn main() i64 {
                mut a = arg(0);
                mut b = 100;
                let r = handle {
                    perform State::set(a + 1);
                    let inner = handle {
                        perform State::set(b + 1)
                    } with {
                        State::get() => resume(a),
                        State::set(value) => { a = value; resume(0) }
                    };
                    inner
                } with {
                    State::get() => resume(b),
                    State::set(value) => { b = value; resume(0) }
                };
                r * 1000 + a * 10 + b
            }
        "#;
        let program = optimized(source);
        assert_eq!(
            count(&program, "main", |inst| matches!(
                inst,
                MirInst::HandlerEnter { .. }
            )),
            0
        );
        // The outer body sees the locals, so the inner set stores 101 and
        // the outer exit writes back 6.
        differential(source, &["5"], 1016);
        differential(source, &["41"], 1052);
    }

    #[test]
    fn reentrant_stateful_recursion_elides_per_activation() {
        let source = r#"
            effect Acc {
                op add(n i64) i64
            }
            fn walk(n i64) i64 {
                mut total = 0;
                handle {
                    if n == 0 { perform Acc::add(arg(0)) } else { walk(n - 1); perform Acc::add(1) }
                } with {
                    Acc::add(k) => { total = total + k; resume(total) }
                }
            }
            fn main() i64 {
                walk(arg(1))
            }
        "#;
        let program = optimized(source);
        assert_eq!(
            count(&program, "walk", |inst| matches!(
                inst,
                MirInst::HandlerEnter { .. }
            )),
            0
        );
        differential(source, &["42", "0"], 42);
        differential(source, &["42", "1"], 1);
        differential(source, &["42", "5"], 1);
    }

    #[test]
    fn optimizing_is_idempotent_over_handler_rewrites() {
        let source = r#"
            effect Ask {
                op ask(n i64) i64
            }
            fn helper(n i64) i64 !Ask {
                perform Ask::ask(n)
            }
            fn main() i64 {
                handle {
                    helper(1) + helper(2)
                } with {
                    Ask::ask(n) => resume(n * 10)
                }
            }
        "#;
        let mut program = optimized(source);
        let before = program.clone();
        optimize(&mut program);
        validate(&program).unwrap();
        assert_eq!(
            program.functions[0].blocks.len(),
            before.functions[0].blocks.len()
        );
        differential(source, &[], 30);
    }
}
