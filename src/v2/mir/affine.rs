//! Closed-form rewrite of wrapping i64 affine loop reductions.
//!
//! [`super::opt`] leaves simple counted loops in their lowered shape:
//!
//! ```text
//! preheader:  LocalSet index = 0; Jump header
//! header:     i = LocalGet index; go = i < bound; Branch go, body, exit
//! body:       ...; LocalSet index = i + 1; Jump header
//! ```
//!
//! When the body is pure code whose only writes are one accumulator update
//! of the form `acc = acc + a*i + b` (any association order, `a` and `b`
//! loop-invariant expressions) plus the index increment, the whole loop
//! computes
//!
//! ```text
//! acc + a * (n*(n-1)/2) + b*n     with n = max(bound, 0), mod 2^64
//! ```
//!
//! and the pass replaces it with straight-line code. Wrapping i64 arithmetic
//! is a ring, so the per-iteration polynomial, its unrolled sum and the
//! closed form all agree mod 2^64 no matter where the additions wrap; that
//! covers arbitrary seeds, negative and huge coefficients, and `bound` up to
//! `i64::MAX`. The triangular number divides the even factor before it
//! multiplies: `n % 2` picks the even one of `n` and `n - 1`, the division by
//! two is exact, and on the computing path `n >= 1`, so neither the division
//! nor the remainder can trap.
//!
//! The body may be one block or a chain of blocks. `opt` inlines pure
//! helpers, splicing their blocks between the call site and its
//! continuation, so a body that called them is a straight path of
//! single-predecessor blocks whose jump arguments become SSA block params.
//! The analysis walks that chain as one straight-line body, binding each
//! block's params to its predecessor's jump args.
//!
//! The rewrite is purely structural: no name, fixture or constant is special.
//! A loop matches only when its bound is invariant, it starts at zero, its
//! body chain has no other visible mutation, call, trap, alias or exit, no
//! value the chain defines is used outside it, and its single back edge is
//! the canonical increment. Polynomial expansion is bounded, so repeated
//! squaring inside a trip stops the match instead of growing without limit.
//! Anything else is left alone.
//!
//! The header and the chain's blocks are replaced in place, so no block
//! index and no other edge in the function moves: the header slot becomes a
//! zero-trip guard that branches to the untouched exit or to the closed-form
//! block that now occupies the chain's first slot; the chain's remaining
//! slots become unreachable empty blocks that forward to the exit, keeping
//! every edge forward. `super::validate` and the ownership analysis,
//! including its dominance proof, re-verify the result afterwards.

use super::{BlockId, LocalId, MirBlock, MirFunction, MirInst, MirProgram, Terminator, ValueId};
use crate::v2::hir::Type;
use crate::v2::syntax::{BinOp, UnaryOp};
use std::collections::{BTreeMap, HashMap};

/// Bound on the monomials of one symbolic polynomial. Products that would
/// exceed it are rejected instead of expanded; repeated squaring of an
/// invariant sum is the natural way to blow past it.
const MAX_POLY_TERMS: usize = 64;

/// Bound on the invariant factors of one monomial, so a chain of squarings
/// of a single invariant stops growing instead of doubling per
/// multiplication. `Index` can appear once by construction and `Old` only
/// alone, so neither counts against the cap.
const MAX_MONOMIAL_FACTORS: usize = 8;

/// Bound on the blocks of one body chain. Inlining splices a handful of
/// blocks per call and `opt` caps inlined code per caller, so a real chain
/// sits far below this; the cap only keeps the walk linear.
const MAX_CHAIN_BLOCKS: usize = 64;

/// Bound on the instructions of one body chain, for the same purpose.
const MAX_CHAIN_INSTRUCTIONS: usize = 256;

/// Runs the affine reduction rewrite over every function until nothing matches.
pub(super) fn optimize(program: &mut MirProgram) {
    for function in &mut program.functions {
        while let Some(rewrite) = find_rewrite(function) {
            apply_rewrite(function, &rewrite);
        }
    }
}

/// One factor of a symbolic monomial over the loop's symbolic variables.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Factor {
    /// This iteration's index value.
    Index,
    /// The accumulator's value at body entry.
    Old,
    /// An SSA value defined outside the loop, fixed for the whole trip.
    Atom(ValueId),
    /// A mutable local never written inside the loop, so fixed as well.
    Local(LocalId),
}

/// A symbolic polynomial with coefficients in Z/2^64, the same wrapping
/// arithmetic the generated code uses, over monomials of [`Factor`].
#[derive(Clone, Default, Debug)]
struct Poly(BTreeMap<Vec<Factor>, i64>);

impl Poly {
    fn constant(value: i64) -> Self {
        let mut map = BTreeMap::new();
        if value != 0 {
            map.insert(Vec::new(), value);
        }
        Poly(map)
    }

    fn single(factor: Factor) -> Self {
        let mut map = BTreeMap::new();
        map.insert(vec![factor], 1);
        Poly(map)
    }

    fn normalize(&mut self) {
        self.0.retain(|_, coeff| *coeff != 0);
    }

    /// `self + sign * other`; addition cannot invent a forbidden monomial.
    fn add_scaled(&self, other: &Poly, sign: i64) -> Poly {
        let mut out = self.clone();
        for (mono, coeff) in &other.0 {
            let slot = out.0.entry(mono.clone()).or_insert(0);
            *slot = slot.wrapping_add(coeff.wrapping_mul(sign));
        }
        out.normalize();
        out
    }

    fn scale(&self, factor: i64) -> Poly {
        let mut out = self.clone();
        for coeff in out.0.values_mut() {
            *coeff = coeff.wrapping_mul(factor);
        }
        out.normalize();
        out
    }

    /// `self * other`, or `None` when the product would leave the reduction
    /// shape: `index * index`, `old * old`, `old` scaled by anything but
    /// an integer, or a product too large to expand eagerly. The two caps
    /// bound the work and the result: monomial count before combining,
    /// invariant factor count per monomial before concatenating.
    fn mul(&self, other: &Poly) -> Option<Poly> {
        if self.0.len().saturating_mul(other.0.len()) > MAX_POLY_TERMS {
            return None;
        }
        let invariant_factors =
            |mono: &[Factor]| mono.iter().filter(|f| **f != Factor::Index).count();
        let mut out = Poly::default();
        for (left, left_coeff) in &self.0 {
            for (right, right_coeff) in &other.0 {
                if invariant_factors(left) + invariant_factors(right) > MAX_MONOMIAL_FACTORS {
                    return None;
                }
                let mut mono = left.iter().chain(right).cloned().collect::<Vec<_>>();
                mono.sort();
                if !monomial_is_affine(&mono) {
                    return None;
                }
                let coeff = left_coeff.wrapping_mul(*right_coeff);
                let slot = out.0.entry(mono).or_insert(0);
                *slot = slot.wrapping_add(coeff);
            }
        }
        out.normalize();
        Some(out)
    }
}

/// `index` at most once, and `old` only alone: its coefficient must stay an
/// integer that the final check pins to exactly one.
fn monomial_is_affine(mono: &[Factor]) -> bool {
    let index = mono.iter().filter(|f| **f == Factor::Index).count();
    let old = mono.iter().filter(|f| **f == Factor::Old).count();
    if old > 0 {
        return mono == [Factor::Old];
    }
    index <= 1
}

/// One factor of a loop-invariant product: everything the closed form may
/// multiply and add after the loop is gone.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Leaf {
    Value(ValueId),
    Local(LocalId),
}

/// A polynomial over loop-invariant leaves with wrapping i64 coefficients.
#[derive(Clone, Default, Debug)]
struct Invariants(BTreeMap<Vec<Leaf>, i64>);

impl Invariants {
    fn is_zero(&self) -> bool {
        self.0.values().all(|coeff| *coeff == 0)
    }

    fn add(&mut self, mono: Vec<Leaf>, coeff: i64) {
        let slot = self.0.entry(mono).or_insert(0);
        *slot = slot.wrapping_add(coeff);
    }
}

/// The reduction a matched loop body performs.
struct Reduction {
    /// The single accumulator local the body writes.
    acc: LocalId,
    /// The index coefficient `a`.
    slope: Invariants,
    /// The per-iteration constant `b`.
    offset: Invariants,
}

/// Splits a body-final polynomial into `acc*1 + slope*i + offset`, or `None`
/// when the accumulator's coefficient is not exactly one. `Index` sorts
/// first inside monomials, so it is always the leading factor to strip.
fn extract_reduction(acc: LocalId, poly: &Poly) -> Option<Reduction> {
    let (mut old, mut slope, mut offset) = (0i64, Invariants::default(), Invariants::default());
    for (mono, coeff) in &poly.0 {
        if mono.as_slice() == [Factor::Old] {
            old = old.wrapping_add(*coeff);
        } else if mono.first() == Some(&Factor::Index) {
            let mut leaves = Vec::with_capacity(mono.len() - 1);
            for factor in &mono[1..] {
                leaves.push(match factor {
                    Factor::Atom(value) => Leaf::Value(*value),
                    Factor::Local(local) => Leaf::Local(*local),
                    // `old` only appears alone and `index` leads its monomial.
                    Factor::Index | Factor::Old => return None,
                });
            }
            slope.add(leaves, *coeff);
        } else {
            let mut leaves = Vec::with_capacity(mono.len());
            for factor in mono {
                leaves.push(match factor {
                    Factor::Atom(value) => Leaf::Value(*value),
                    Factor::Local(local) => Leaf::Local(*local),
                    Factor::Index | Factor::Old => return None,
                });
            }
            offset.add(leaves, *coeff);
        }
    }
    if old != 1 {
        return None;
    }
    // Both maps were built with wrapping sums, so zero coefficients can
    // survive; drop them so emission can test for a zero polynomial.
    slope.0.retain(|_, coeff| *coeff != 0);
    offset.0.retain(|_, coeff| *coeff != 0);
    Some(Reduction { acc, slope, offset })
}

/// One matched loop, ready to be replaced.
struct Rewrite {
    /// Block slot holding the loop header; becomes the zero-trip guard.
    header: BlockId,
    /// The body's blocks in trip order: single-predecessor blocks spliced in
    /// by inlining, ending with the block that closes the loop. The first
    /// slot becomes the closed form, the rest unreachable empty blocks.
    chain: Vec<BlockId>,
    /// The loop exit, kept as the target of both new paths.
    exit: BlockId,
    /// The invariant trip bound.
    bound: ValueId,
    /// The accumulator local.
    acc: LocalId,
    /// The index coefficient `a`.
    slope: Invariants,
    /// The per-iteration constant `b`.
    offset: Invariants,
}

/// Finds the first loop in the function the pass can rewrite.
fn find_rewrite(function: &MirFunction) -> Option<Rewrite> {
    let mut preds = vec![Vec::new(); function.blocks.len()];
    let mut handler_exits = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        if let Some(terminator) = &block.terminator {
            match terminator {
                Terminator::Jump { target, .. } => preds[*target].push(index),
                Terminator::Branch {
                    then_target,
                    else_target,
                    ..
                } => {
                    preds[*then_target].push(index);
                    preds[*else_target].push(index);
                }
                _ => {}
            }
        }
        for inst in &block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                handler_exits.push(*unwind);
            }
        }
    }
    let definitions = definition_blocks(function);
    for header in 0..function.blocks.len() {
        if let Some(rewrite) = match_header(function, header, &preds, &handler_exits, &definitions)
        {
            return Some(rewrite);
        }
    }
    None
}

/// Every value's defining block: a block parameter or instruction destination.
fn definition_blocks(function: &MirFunction) -> HashMap<ValueId, BlockId> {
    let mut definitions = HashMap::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for param in &block.params {
            definitions.insert(*param, index);
        }
        for inst in &block.instructions {
            if let Some(dst) = inst.destination() {
                definitions.insert(dst, index);
            }
        }
    }
    definitions
}

/// Matches one header block against the canonical counted-loop shape and
/// analyzes its body chain.
fn match_header(
    function: &MirFunction,
    header: BlockId,
    preds: &[Vec<BlockId>],
    handler_exits: &[BlockId],
    definitions: &HashMap<ValueId, BlockId>,
) -> Option<Rewrite> {
    let header_block = function.blocks.get(header)?;
    let (condition, first, exit) = match header_block.terminator.as_ref()? {
        Terminator::Branch {
            condition,
            then_target,
            then_args,
            else_target,
            else_args,
        } if then_args.is_empty() && else_args.is_empty() && then_target != else_target => {
            (*condition, *then_target, *else_target)
        }
        _ => return None,
    };
    if first == header || exit == header || exit == first {
        return None;
    }
    if header_block.instructions.len() != 2 {
        return None;
    }
    let (index_local, bound) = match (&header_block.instructions[0], &header_block.instructions[1])
    {
        (
            MirInst::LocalGet {
                dst: read,
                local: index_local,
            },
            MirInst::Binary {
                dst,
                op: BinOp::Lt,
                left,
                right,
            },
        ) if dst == &condition && left == read => (*index_local, *right),
        _ => return None,
    };
    if handler_exits.contains(&header) {
        return None;
    }
    // The body is a chain of single-predecessor blocks: inlining splices a
    // helper's blocks between the call site and its continuation, so a body
    // that called pure helpers is a straight path of jumps whose arguments
    // become SSA block params.
    let chain = follow_chain(function, first, header, exit, preds, handler_exits)?;

    // The preheader is the single predecessor other than the back edge, so
    // the loop is entered from exactly one place, by a plain jump.
    let back = *chain.last()?;
    let header_preds = preds.get(header)?;
    if header_preds.len() != 2 {
        return None;
    }
    let preheader = if header_preds[0] == back {
        header_preds[1]
    } else if header_preds[1] == back {
        header_preds[0]
    } else {
        return None;
    };
    if preheader == header || preheader == exit || chain.contains(&preheader) {
        return None;
    }
    match function.blocks.get(preheader)?.terminator.as_ref()? {
        Terminator::Jump { target, args } if *target == header && args.is_empty() => {}
        _ => return None,
    }
    // The exit joins without block parameters.
    if !function.blocks.get(exit)?.params.is_empty() {
        return None;
    }
    // Backends materialize definitions walking blocks in index order; the
    // replacement keeps the header and chain slots, so the same order must
    // hold for the edges that survive.
    if !(preheader < header && *chain.last()? < exit) {
        return None;
    }
    // The bound must be fixed for the whole trip.
    match definitions.get(&bound) {
        Some(block) if *block != header && !chain.contains(block) => {}
        _ => return None,
    }
    // The chain's temporaries may not escape: their ids are recycled below.
    if region_defs_are_used_outside(function, header, &chain) {
        return None;
    }
    if !index_is_zero_based(function, header, &chain, index_local) {
        return None;
    }
    let reduction = analyze_chain(function, &chain, header, index_local, definitions)?;
    Some(Rewrite {
        header,
        chain,
        exit,
        bound,
        acc: reduction.acc,
        slope: reduction.slope,
        offset: reduction.offset,
    })
}

/// Follows the body's straight path of single-predecessor blocks from the
/// header's branch target to the block whose jump closes the loop, or `None`
/// when the path branches, traps, exits, is entered from elsewhere or grows
/// past the chain caps.
fn follow_chain(
    function: &MirFunction,
    first: BlockId,
    header: BlockId,
    exit: BlockId,
    preds: &[Vec<BlockId>],
    handler_exits: &[BlockId],
) -> Option<Vec<BlockId>> {
    let mut chain = Vec::new();
    let mut instructions = 0;
    let mut current = first;
    loop {
        if chain.len() >= MAX_CHAIN_BLOCKS || current == header || current == exit {
            return None;
        }
        if handler_exits.contains(&current) {
            return None;
        }
        // Every chain block has exactly one predecessor, the block before it
        // on the path (the header for the first), so nothing else can enter
        // the chain and the path cannot cycle.
        let expected = chain.last().copied().unwrap_or(header);
        let current_preds = preds.get(current)?;
        if current_preds.len() != 1 || current_preds[0] != expected {
            return None;
        }
        // Ascending block order below the exit keeps the backends'
        // index-order discipline and leaves no stray back edge to clear.
        if !(expected < current && current < exit) {
            return None;
        }
        let block = function.blocks.get(current)?;
        instructions += block.instructions.len();
        if instructions > MAX_CHAIN_INSTRUCTIONS {
            return None;
        }
        match block.terminator.as_ref()? {
            Terminator::Jump { target, args } => {
                if *target == header {
                    if !args.is_empty() {
                        return None;
                    }
                    chain.push(current);
                    return Some(chain);
                }
                chain.push(current);
                current = *target;
            }
            // Branches, traps and returns inside the body stay loops.
            _ => return None,
        }
    }
}

/// Rejects loops whose header or body chain defines a value read outside
/// the region. The rewrite recycles those ids, so an outside use would read
/// the wrong definition; a use below the chain would also break the
/// backends' index-order discipline.
pub(super) fn region_defs_are_used_outside(
    function: &MirFunction,
    header: BlockId,
    chain: &[BlockId],
) -> bool {
    let mut defs = std::collections::HashSet::new();
    for slot in std::iter::once(header).chain(chain.iter().copied()) {
        for inst in &function.blocks[slot].instructions {
            if let Some(dst) = inst.destination() {
                defs.insert(dst);
            }
        }
        for param in &function.blocks[slot].params {
            defs.insert(*param);
        }
    }
    for (index, block) in function.blocks.iter().enumerate() {
        if index == header || chain.contains(&index) {
            continue;
        }
        let mut used = false;
        let mut reads = |value: ValueId| used |= defs.contains(&value);
        for inst in &block.instructions {
            inst_uses(inst, &mut reads);
        }
        if let Some(terminator) = &block.terminator {
            terminator_uses(terminator, &mut reads);
        }
        if used {
            return true;
        }
    }
    false
}

/// Every SSA value an instruction reads.
fn inst_uses(inst: &MirInst, reads: &mut impl FnMut(ValueId)) {
    match inst {
        MirInst::Struct { fields, .. } | MirInst::Variant { fields, .. } => {
            for (_, value) in fields {
                reads(*value);
            }
        }
        MirInst::Tag { base, .. }
        | MirInst::Payload { base, .. }
        | MirInst::FieldGet { base, .. }
        | MirInst::BufferLen { buffer: base, .. }
        | MirInst::BufferFree { buffer: base, .. }
        | MirInst::HandlerExit { frame: base, .. }
        | MirInst::FrameLoad { frame: base, .. } => reads(*base),
        MirInst::FieldSet { value, .. }
        | MirInst::Unary { value, .. }
        | MirInst::LocalSet { value, .. }
        | MirInst::WriteByte { byte: value, .. }
        | MirInst::Arg { index: value, .. } => reads(*value),
        MirInst::Binary { left, right, .. } => {
            reads(*left);
            reads(*right);
        }
        MirInst::CallIndirect { callee, args, .. } => {
            reads(*callee);
            for arg in args {
                reads(*arg);
            }
        }
        MirInst::Call { args, .. } => {
            for arg in args {
                reads(*arg);
            }
        }
        MirInst::BytesOf { string, .. } => reads(*string),
        MirInst::Subslice { buffer, start, end, .. } => {
            reads(*buffer);
            reads(*start);
            reads(*end);
        }
        MirInst::BufferAlloc { len, fill, .. } => {
            reads(*len);
            reads(*fill);
        }
        MirInst::BufferLoad { buffer, index, .. } => {
            reads(*buffer);
            reads(*index);
        }
        MirInst::BufferStore {
            buffer,
            index,
            value,
            ..
        } => {
            reads(*buffer);
            reads(*index);
            reads(*value);
        }
        MirInst::EffectAbort { frame, value, .. } => {
            reads(*frame);
            reads(*value);
        }
        MirInst::EffectDispatch { frame, args, .. } => {
            reads(*frame);
            for arg in args {
                reads(*arg);
            }
        }
        MirInst::HandlerEnter { captures, .. } => {
            for capture in captures {
                reads(*capture);
            }
        }
        MirInst::FrameStore { frame, value, .. } => {
            reads(*frame);
            reads(*value);
        }
        MirInst::FuncAddr { .. }
        | MirInst::CStr { .. }
        | MirInst::Const { .. }
        | MirInst::FloatConst { .. }
        | MirInst::LocalGet { .. }
        | MirInst::ReadByte { .. }
        | MirInst::EffectFind { .. }
        | MirInst::EffectPending { .. }
        | MirInst::EffectTake { .. } => {}
    }
}

/// Every SSA value a terminator reads.
fn terminator_uses(terminator: &Terminator, reads: &mut impl FnMut(ValueId)) {
    match terminator {
        Terminator::Jump { args, .. } => {
            for arg in args {
                reads(*arg);
            }
        }
        Terminator::Branch {
            condition,
            then_args,
            else_args,
            ..
        } => {
            reads(*condition);
            for arg in then_args.iter().chain(else_args) {
                reads(*arg);
            }
        }
        Terminator::Return { value } => reads(*value),
        Terminator::RuntimeError { .. } | Terminator::Propagate => {}
    }
}

/// The index local must be written exactly once outside the loop with a
/// literal zero, incremented exactly once inside the body chain, and read
/// nowhere else.
fn index_is_zero_based(
    function: &MirFunction,
    header: BlockId,
    chain: &[BlockId],
    index_local: LocalId,
) -> bool {
    let mut init: Option<(BlockId, ValueId)> = None;
    let mut increments = 0;
    for (index, block) in function.blocks.iter().enumerate() {
        for inst in &block.instructions {
            match inst {
                MirInst::LocalSet { local, value } if *local == index_local => {
                    if chain.contains(&index) {
                        increments += 1;
                    } else if index == header || init.is_some() {
                        return false;
                    } else {
                        init = Some((index, *value));
                    }
                }
                MirInst::LocalGet { local, .. } if *local == index_local => {
                    if index != header && !chain.contains(&index) {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    if increments != 1 {
        return false;
    }
    let Some((block, value)) = init else {
        return false;
    };
    // The initial store must run before the loop, which also keeps the
    // backend's block order discipline intact.
    block < header
        && function.blocks.get(block).is_some_and(|block| {
            block
                .instructions
                .iter()
                .any(|inst| matches!(inst, MirInst::Const { dst, value: 0 } if *dst == value))
        })
}

/// Symbolically executes the body chain once, proving it is a pure affine
/// update of exactly one accumulator plus the canonical increment. The
/// chain's block params carry its predecessor's jump args, so helper
/// temporaries flow across blocks exactly as SSA values do inside one.
fn analyze_chain(
    function: &MirFunction,
    chain: &[BlockId],
    header: BlockId,
    index_local: LocalId,
    definitions: &HashMap<ValueId, BlockId>,
) -> Option<Reduction> {
    // Exactly one mutable local other than the index may be written anywhere
    // in the chain; it is the accumulator. Several stores to it are fine as
    // long as the final value is affine.
    let mut acc: Option<LocalId> = None;
    for &slot in chain {
        for inst in &function.blocks.get(slot)?.instructions {
            if let MirInst::LocalSet { local, .. } = inst {
                if *local != index_local {
                    if acc.is_some_and(|acc| acc != *local) {
                        return None;
                    }
                    acc = Some(*local);
                }
            }
        }
    }
    let acc = acc?;
    if acc == index_local || function.locals.get(acc).copied() != Some(Type::I64) {
        return None;
    }

    let is_i64 = |value: ValueId| function.values.get(value) == Some(&Type::I64);
    let mut values: HashMap<ValueId, Poly> = HashMap::new();
    let mut acc_current = Poly::single(Factor::Old);
    let mut acc_final: Option<Poly> = None;
    let mut incremented = false;
    // Values defined inside the chain evaluate symbolically; anything else
    // must be defined outside the loop, which makes it invariant.
    let resolve = |value: ValueId, values: &HashMap<ValueId, Poly>| -> Option<Poly> {
        if let Some(poly) = values.get(&value) {
            return Some(poly.clone());
        }
        match definitions.get(&value) {
            Some(block) if *block != header && !chain.contains(block) => {
                Some(Poly::single(Factor::Atom(value)))
            }
            _ => None,
        }
    };
    for (position, &slot) in chain.iter().enumerate() {
        let block = function.blocks.get(slot)?;
        // Each block's params are its predecessor's jump args; binding them
        // extends the symbolic state across the edge. The first block hangs
        // off the header's branch, which passes no args.
        let args: &[ValueId] = if position == 0 {
            match function.blocks.get(header)?.terminator.as_ref()? {
                Terminator::Branch { then_args, .. } => then_args,
                _ => return None,
            }
        } else {
            match function
                .blocks
                .get(chain[position - 1])?
                .terminator
                .as_ref()?
            {
                Terminator::Jump { args, .. } => args,
                _ => return None,
            }
        };
        if args.len() != block.params.len() {
            return None;
        }
        for (param, arg) in block.params.iter().zip(args) {
            if !is_i64(*param) || !is_i64(*arg) {
                return None;
            }
            let poly = resolve(*arg, &values)?;
            values.insert(*param, poly);
        }
        for inst in &block.instructions {
            match inst {
                MirInst::LocalGet { dst, local } => {
                    if !is_i64(*dst) {
                        return None;
                    }
                    let poly = if *local == index_local {
                        if incremented {
                            return None;
                        }
                        Poly::single(Factor::Index)
                    } else if *local == acc {
                        acc_current.clone()
                    } else {
                        Poly::single(Factor::Local(*local))
                    };
                    values.insert(*dst, poly);
                }
                MirInst::Const { dst, value } => {
                    if !is_i64(*dst) {
                        return None;
                    }
                    values.insert(*dst, Poly::constant(*value));
                }
                MirInst::Unary {
                    dst,
                    op: UnaryOp::Neg,
                    value,
                } => {
                    if !is_i64(*dst) || !is_i64(*value) {
                        return None;
                    }
                    let poly = resolve(*value, &values)?.scale(-1);
                    if poly.0.len() > MAX_POLY_TERMS {
                        return None;
                    }
                    values.insert(*dst, poly);
                }
                MirInst::Binary {
                    dst,
                    op,
                    left,
                    right,
                } => {
                    if !is_i64(*dst) || !is_i64(*left) || !is_i64(*right) {
                        return None;
                    }
                    let lhs = resolve(*left, &values)?;
                    let rhs = resolve(*right, &values)?;
                    let poly = match op {
                        BinOp::Add => lhs.add_scaled(&rhs, 1),
                        BinOp::Sub => lhs.add_scaled(&rhs, -1),
                        BinOp::Mul => lhs.mul(&rhs)?,
                        // Comparisons and trapping division stay loops.
                        _ => return None,
                    };
                    if poly.0.len() > MAX_POLY_TERMS {
                        return None;
                    }
                    values.insert(*dst, poly);
                }
                MirInst::LocalSet { local, value } => {
                    let poly = resolve(*value, &values)?;
                    if poly.0.len() > MAX_POLY_TERMS {
                        return None;
                    }
                    if *local == index_local {
                        if incremented || !is_increment(&poly) {
                            return None;
                        }
                        incremented = true;
                    } else if *local == acc {
                        acc_current = poly.clone();
                        acc_final = Some(poly);
                    } else {
                        return None;
                    }
                }
                // Anything else is a call, trap, memory or effect: leave the
                // whole loop alone.
                _ => return None,
            }
        }
    }
    extract_reduction(acc, &acc_final?)
}

/// The only legal index step is `index + 1`, including any wrapping shape of
/// it the body's arithmetic produced.
fn is_increment(poly: &Poly) -> bool {
    let mut expected = BTreeMap::new();
    expected.insert(vec![Factor::Index], 1i64);
    expected.insert(Vec::new(), 1);
    poly.0 == expected
}

/// Replaces the matched loop: the header slot becomes the zero-trip guard,
/// the chain's first slot the closed form, and the chain's remaining slots
/// unreachable empty blocks that forward to the exit. Every other block and
/// edge is untouched.
fn apply_rewrite(function: &mut MirFunction, rewrite: &Rewrite) {
    // The replaced blocks orphan their SSA definitions. Their ids are
    // recycled for the new code, and any surplus gets a dead pure constant so
    // every id keeps exactly one definition; uses of the orphaned values
    // outside the region are rejected before the rewrite, so they could only
    // live inside the removed blocks. All of them are i64 or bool: the
    // analysis narrowed every chain destination and param to i64, and the
    // header holds an i64 index read and a bool comparison.
    let mut pool: Vec<ValueId> = Vec::new();
    for slot in std::iter::once(rewrite.header).chain(rewrite.chain.iter().copied()) {
        for inst in &function.blocks[slot].instructions {
            if let Some(dst) = inst.destination() {
                pool.push(dst);
            }
        }
        for param in &function.blocks[slot].params {
            pool.push(*param);
        }
    }

    // Zero or negative trips leave the accumulator alone, exactly like the
    // loop's `0 < bound` test.
    let mut guard_instructions = Vec::new();
    let zero = fresh(function, &mut pool, Type::I64);
    guard_instructions.push(MirInst::Const {
        dst: zero,
        value: 0,
    });
    let guard = fresh(function, &mut pool, Type::Bool);
    guard_instructions.push(MirInst::Binary {
        dst: guard,
        op: BinOp::Le,
        left: rewrite.bound,
        right: zero,
    });

    let mut instructions = Vec::new();
    let entry = fresh(function, &mut pool, Type::I64);
    instructions.push(MirInst::LocalGet {
        dst: entry,
        local: rewrite.acc,
    });
    let mut sum = entry;
    if !rewrite.slope.is_zero() {
        let slope = emit_invariants(function, &mut pool, &mut instructions, &rewrite.slope);
        let two = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Const { dst: two, value: 2 });
        let one = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Const { dst: one, value: 1 });
        // One of `bound` and `bound - 1` is even; halve that one so the
        // product never leaves wrapping arithmetic and never traps.
        let parity = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: parity,
            op: BinOp::Rem,
            left: rewrite.bound,
            right: two,
        });
        let even = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: even,
            op: BinOp::Sub,
            left: rewrite.bound,
            right: parity,
        });
        let before = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: before,
            op: BinOp::Sub,
            left: rewrite.bound,
            right: one,
        });
        let odd = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: odd,
            op: BinOp::Add,
            left: before,
            right: parity,
        });
        let half = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: half,
            op: BinOp::Div,
            left: even,
            right: two,
        });
        let triangular = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: triangular,
            op: BinOp::Mul,
            left: half,
            right: odd,
        });
        let scaled = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: scaled,
            op: BinOp::Mul,
            left: slope,
            right: triangular,
        });
        sum = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: sum,
            op: BinOp::Add,
            left: entry,
            right: scaled,
        });
    }
    if !rewrite.offset.is_zero() {
        let offset = emit_invariants(function, &mut pool, &mut instructions, &rewrite.offset);
        let per_trip = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: per_trip,
            op: BinOp::Mul,
            left: offset,
            right: rewrite.bound,
        });
        let total = fresh(function, &mut pool, Type::I64);
        instructions.push(MirInst::Binary {
            dst: total,
            op: BinOp::Add,
            left: sum,
            right: per_trip,
        });
        sum = total;
    }
    instructions.push(MirInst::LocalSet {
        local: rewrite.acc,
        value: sum,
    });
    // Surplus recycled ids become pure dead constants in the guard block,
    // which runs exactly when the loop region is entered.
    for dst in &pool {
        guard_instructions.push(MirInst::Const {
            dst: *dst,
            value: 0,
        });
    }
    function.blocks[rewrite.header] = MirBlock {
        params: Vec::new(),
        instructions: guard_instructions,
        terminator: Some(Terminator::Branch {
            condition: guard,
            then_target: rewrite.exit,
            then_args: Vec::new(),
            else_target: rewrite.chain[0],
            else_args: Vec::new(),
        }),
    };
    function.blocks[rewrite.chain[0]] = MirBlock {
        params: Vec::new(),
        instructions,
        terminator: Some(Terminator::Jump {
            target: rewrite.exit,
            args: Vec::new(),
        }),
    };
    // The rest of the chain no longer runs; emptying it clears the back edge
    // while keeping every block index and every surviving edge in place.
    // The blocks are unreachable and merely forward, so the ownership
    // analysis skips them and no stray back edge survives.
    for slot in &rewrite.chain[1..] {
        function.blocks[*slot] = MirBlock {
            params: Vec::new(),
            instructions: Vec::new(),
            terminator: Some(Terminator::Jump {
                target: rewrite.exit,
                args: Vec::new(),
            }),
        };
    }
}

/// Materializes an invariant polynomial as straight-line wrapping i64 code.
/// Monomials are emitted in map order, factors in monomial order; wrapping
/// arithmetic makes every order agree, so the canonical form is exact.
fn emit_invariants(
    function: &mut MirFunction,
    pool: &mut Vec<ValueId>,
    instructions: &mut Vec<MirInst>,
    poly: &Invariants,
) -> ValueId {
    let mut sum: Option<ValueId> = None;
    for (mono, coeff) in &poly.0 {
        let mut product: Option<ValueId> = None;
        for leaf in mono {
            let value = match leaf {
                Leaf::Value(value) => *value,
                Leaf::Local(local) => {
                    let dst = fresh(function, pool, Type::I64);
                    instructions.push(MirInst::LocalGet { dst, local: *local });
                    dst
                }
            };
            product = Some(match product {
                None => value,
                Some(left) => {
                    let dst = fresh(function, pool, Type::I64);
                    instructions.push(MirInst::Binary {
                        dst,
                        op: BinOp::Mul,
                        left,
                        right: value,
                    });
                    dst
                }
            });
        }
        // An empty monomial is the integer one; the coefficient scales it.
        let mut term = match product {
            Some(value) => value,
            None => {
                let dst = fresh(function, pool, Type::I64);
                instructions.push(MirInst::Const { dst, value: 1 });
                dst
            }
        };
        if *coeff != 1 {
            let scalar = fresh(function, pool, Type::I64);
            instructions.push(MirInst::Const {
                dst: scalar,
                value: *coeff,
            });
            let dst = fresh(function, pool, Type::I64);
            instructions.push(MirInst::Binary {
                dst,
                op: BinOp::Mul,
                left: term,
                right: scalar,
            });
            term = dst;
        }
        sum = Some(match sum {
            None => term,
            Some(left) => {
                let dst = fresh(function, pool, Type::I64);
                instructions.push(MirInst::Binary {
                    dst,
                    op: BinOp::Add,
                    left,
                    right: term,
                });
                dst
            }
        });
    }
    match sum {
        Some(value) => value,
        None => {
            let dst = fresh(function, pool, Type::I64);
            instructions.push(MirInst::Const { dst, value: 0 });
            dst
        }
    }
}

/// Allocates one SSA value, recycling a same-typed orphaned id when possible.
fn fresh(function: &mut MirFunction, pool: &mut Vec<ValueId>, ty: Type) -> ValueId {
    if let Some(index) = pool.iter().position(|dst| function.values[*dst] == ty) {
        return pool.swap_remove(index);
    }
    function.values.push(ty);
    function.values.len() - 1
}
