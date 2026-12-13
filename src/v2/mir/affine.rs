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
//! When the body is pure straight-line code whose only writes are one
//! accumulator update of the form `acc = acc + a*i + b` (any association
//! order, `a` and `b` loop-invariant expressions) plus the index increment,
//! the whole loop computes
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
//! The rewrite is purely structural: no name, fixture or constant is special.
//! A loop matches only when its bound is invariant, it starts at zero, its
//! body has no other visible mutation, call, trap, alias or exit, and its
//! single back edge is the canonical increment. Anything else is left alone.
//!
//! The header and body blocks are replaced in place, so no block index and
//! no other edge in the function moves: the header slot becomes a zero-trip
//! guard that branches to the untouched exit or to the closed-form block that
//! now occupies the body slot. `super::validate` and the ownership analysis,
//! including its dominance proof, re-verify the result afterwards.

use super::{BlockId, LocalId, MirBlock, MirFunction, MirInst, MirProgram, Terminator, ValueId};
use crate::v2::hir::Type;
use crate::v2::syntax::{BinOp, UnaryOp};
use std::collections::{BTreeMap, HashMap};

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
    /// shape: `index * index`, `old * old`, or `old` scaled by anything but
    /// an integer.
    fn mul(&self, other: &Poly) -> Option<Poly> {
        let mut out = Poly::default();
        for (left, left_coeff) in &self.0 {
            for (right, right_coeff) in &other.0 {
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
    /// Block slot holding the loop body; becomes the closed form.
    body: BlockId,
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
/// analyzes its body.
fn match_header(
    function: &MirFunction,
    header: BlockId,
    preds: &[Vec<BlockId>],
    handler_exits: &[BlockId],
    definitions: &HashMap<ValueId, BlockId>,
) -> Option<Rewrite> {
    let header_block = function.blocks.get(header)?;
    let (condition, body, exit) = match header_block.terminator.as_ref()? {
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
    if body == header || exit == header || exit == body {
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

    // The preheader is the single predecessor other than the body, the body
    // is reachable only from the header, and the preheader enters by a plain
    // jump, so the loop is entered from exactly one place.
    let header_preds = preds.get(header)?;
    if header_preds.len() != 2 {
        return None;
    }
    let preheader = if header_preds[0] == body {
        header_preds[1]
    } else if header_preds[1] == body {
        header_preds[0]
    } else {
        return None;
    };
    if preheader == header || preheader == body || preheader == exit {
        return None;
    }
    let body_preds = preds.get(body)?;
    if body_preds.len() != 1 || body_preds[0] != header {
        return None;
    }
    match function.blocks.get(preheader)?.terminator.as_ref()? {
        Terminator::Jump { target, args } if *target == header && args.is_empty() => {}
        _ => return None,
    }
    // The exit joins without block parameters, and the body's only edge is
    // the canonical increment back to the header.
    if !function.blocks.get(exit)?.params.is_empty() {
        return None;
    }
    match function.blocks.get(body)?.terminator.as_ref()? {
        Terminator::Jump { target, args } if *target == header && args.is_empty() => {}
        _ => return None,
    }
    // Backends materialize definitions walking blocks in index order; the
    // replacement keeps the header and body slots, so the same order must
    // hold for the edges that survive.
    if !(preheader < header && header < body && body < exit) {
        return None;
    }
    if handler_exits.contains(&header) || handler_exits.contains(&body) {
        return None;
    }
    if !index_is_zero_based(function, header, body, index_local) {
        return None;
    }
    // The bound must be fixed for the whole trip.
    match definitions.get(&bound) {
        Some(block) if *block != header && *block != body => {}
        _ => return None,
    }
    let reduction = analyze_body(function, body, header, index_local, definitions)?;
    Some(Rewrite {
        header,
        body,
        exit,
        bound,
        acc: reduction.acc,
        slope: reduction.slope,
        offset: reduction.offset,
    })
}

/// The index local must be written exactly once outside the loop with a
/// literal zero, incremented exactly once inside it, and read nowhere else.
fn index_is_zero_based(
    function: &MirFunction,
    header: BlockId,
    body: BlockId,
    index_local: LocalId,
) -> bool {
    let mut init: Option<(BlockId, ValueId)> = None;
    let mut increments = 0;
    for (index, block) in function.blocks.iter().enumerate() {
        for inst in &block.instructions {
            match inst {
                MirInst::LocalSet { local, value } if *local == index_local => {
                    if index == body {
                        increments += 1;
                    } else if index == header || init.is_some() {
                        return false;
                    } else {
                        init = Some((index, *value));
                    }
                }
                MirInst::LocalGet { local, .. } if *local == index_local => {
                    if index != header && index != body {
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

/// Symbolically executes the body once, proving it is a pure affine update of
/// exactly one accumulator plus the canonical increment.
fn analyze_body(
    function: &MirFunction,
    body: BlockId,
    header: BlockId,
    index_local: LocalId,
    definitions: &HashMap<ValueId, BlockId>,
) -> Option<Reduction> {
    let block = function.blocks.get(body)?;
    // Exactly one mutable local other than the index may be written; it is
    // the accumulator. Several stores to it are fine as long as the final
    // value is affine.
    let mut acc: Option<LocalId> = None;
    for inst in &block.instructions {
        if let MirInst::LocalSet { local, .. } = inst {
            if *local != index_local {
                if acc.is_some_and(|acc| acc != *local) {
                    return None;
                }
                acc = Some(*local);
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
    // Values defined inside the body evaluate symbolically; anything else
    // must be defined outside the loop, which makes it invariant.
    let resolve = |value: ValueId, values: &HashMap<ValueId, Poly>| -> Option<Poly> {
        if let Some(poly) = values.get(&value) {
            return Some(poly.clone());
        }
        match definitions.get(&value) {
            Some(block) if *block != header && *block != body => {
                Some(Poly::single(Factor::Atom(value)))
            }
            _ => None,
        }
    };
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
                values.insert(*dst, poly);
            }
            MirInst::LocalSet { local, value } => {
                let poly = resolve(*value, &values)?;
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
/// the body slot the closed form. Every other block and edge is untouched.
fn apply_rewrite(function: &mut MirFunction, rewrite: &Rewrite) {
    // The two replaced blocks orphan their SSA definitions. Their ids are
    // recycled for the new code, and any surplus gets a dead pure constant so
    // every id keeps exactly one definition; uses of the orphaned values
    // could only live inside the removed blocks. All of them are i64 or bool:
    // the analysis narrowed every body destination to i64, and the header
    // holds an i64 index read and a bool comparison.
    let mut pool: Vec<ValueId> = Vec::new();
    for slot in [rewrite.header, rewrite.body] {
        for inst in &function.blocks[slot].instructions {
            if let Some(dst) = inst.destination() {
                pool.push(dst);
            }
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
            else_target: rewrite.body,
            else_args: Vec::new(),
        }),
    };
    function.blocks[rewrite.body] = MirBlock {
        params: Vec::new(),
        instructions,
        terminator: Some(Terminator::Jump {
            target: rewrite.exit,
            args: Vec::new(),
        }),
    };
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
