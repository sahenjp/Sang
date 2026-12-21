//! Emits Lean 4 safety certificates for pure scalar MIR functions.
//! Z3 stays untrusted: only MIR that maps onto `Sang.Expr` and whose
//! division guards the exporter can discharge produces a file.

use super::super::hir::{HirProgram, Type};
use super::super::mir::{self, MirBlock, MirFunction, MirInst, MirProgram, Terminator};
use super::super::syntax::{BinOp, UnaryOp};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

const MAX_DEPTH: usize = 32;
const MAX_UNROLL: i64 = 32;
const MAX_NODES: usize = 100_000;
const MINUS_ONE: i64 = -1;

#[derive(Debug)]
pub struct Export {
    pub function: String,
    /// Ok carries the emitted file name; Err carries the fail-closed reason.
    pub result: Result<String, String>,
}

/// Writes one `NAME.lean` certificate per exportable function into `dir`.
pub fn export(hir: &HirProgram, dir: &Path) -> Result<Vec<Export>, String> {
    let program = mir::build_with_debug(hir, true).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut exports = Vec::new();
    for f in &program.functions {
        let result = certificate(&program, f);
        if let Ok((name, text)) = &result {
            let path = dir.join(name);
            std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        exports.push(Export {
            function: f.name.clone(),
            result: result.map(|(name, _)| name),
        });
    }
    Ok(exports)
}

// ---------------------------------------------------------------------------
// Term IR: the exported deep embedding of one MIR function body.
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Debug)]
enum Term {
    Const(i64),
    Ref(usize),
    Neg(Box<Term>),
    Op(BinOp, Box<Term>, Box<Term>),
    Ite(Box<Term>, Box<Term>, Box<Term>),
    /// Interpretation marker while recovering affine loop coefficients.
    Marker(&'static str),
    /// Stand-in for an affine-reduced loop's result.
    LoopResult,
}

fn is_cmp(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
    )
}

fn is_div(op: BinOp) -> bool {
    matches!(op, BinOp::Div | BinOp::Rem)
}

fn contains(term: &Term, f: &impl Fn(&Term) -> bool) -> bool {
    if f(term) {
        return true;
    }
    match term {
        Term::Ite(c, y, n) => contains(c, f) || contains(y, f) || contains(n, f),
        Term::Op(_, a, b) => contains(a, f) || contains(b, f),
        Term::Neg(a) => contains(a, f),
        _ => false,
    }
}

fn map_op(op: BinOp) -> Result<(), String> {
    match op {
        BinOp::And | BinOp::Or => Err("logical operation without short-circuit CFG".into()),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Symbolic execution of the debug MIR, mirroring the Z3 encoder's CFG walk.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Flow {
    reach: Term,
    locals: Vec<Option<Term>>,
    args: Vec<Term>,
}

struct Frame {
    values: Vec<Option<Term>>,
    path: Flow,
    result: Term,
}

enum Outcome {
    Block(Term),
    Affine(Affine),
}

struct Affine {
    seed: Term,
    slope: Term,
    offset: Term,
    bound: Term,
}

enum Counted {
    None,
    Unrolled,
    Affine(Affine),
}

struct Ctx {
    args: HashMap<usize, usize>,
    slots: usize,
    nodes: usize,
}

impl Frame {
    fn value(&self, id: usize) -> Result<&Term, String> {
        self.values[id]
            .as_ref()
            .ok_or_else(|| "undefined SSA value".to_string())
    }

    fn local(&self, id: usize) -> Result<&Term, String> {
        self.path.locals[id]
            .as_ref()
            .ok_or_else(|| "uninitialized local".to_string())
    }

    fn args(&self, ids: &[usize]) -> Result<Vec<Term>, String> {
        ids.iter().map(|&id| Ok(self.value(id)?.clone())).collect()
    }
}

impl Ctx {
    fn charge(&mut self, nodes: usize) -> Result<(), String> {
        self.nodes += nodes;
        if self.nodes > MAX_NODES {
            return Err("export budget exceeded".into());
        }
        Ok(())
    }

    fn arg_slot(&mut self, index: usize) -> Term {
        if let Some(&slot) = self.args.get(&index) {
            return Term::Ref(slot);
        }
        let slot = self.slots;
        self.slots += 1;
        self.args.insert(index, slot);
        Term::Ref(slot)
    }

    fn function(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        args: Vec<Term>,
        depth: usize,
    ) -> Result<Outcome, String> {
        if f.blocks.is_empty() || f.blocks[0].params.len() != args.len() {
            return Err("invalid function entry".into());
        }
        if depth >= MAX_DEPTH {
            return Err("recursive or deep call".into());
        }
        for ty in f.params.iter().chain([&f.return_type]) {
            if !matches!(ty, Type::I64 | Type::Bool | Type::Unit) {
                return Err("unsupported signature".into());
            }
        }
        self.charge(f.values.len() + f.blocks.len())?;
        let (_, preds, order) = mir::cfg::compute_cfg(f);
        let mut incoming: Vec<Option<Flow>> = vec![None; f.blocks.len()];
        let mut visited = vec![false; f.blocks.len()];
        let frame = &mut Frame {
            values: vec![None; f.values.len()],
            path: Flow {
                reach: Term::Const(1),
                locals: vec![None; f.locals.len()],
                args,
            },
            result: Term::Const(0),
        };
        incoming[0] = Some(frame.path.clone());
        let mut affine = None;
        for id in order {
            let Some(path) = incoming[id].take() else {
                continue;
            };
            visited[id] = true;
            frame.path = path;
            let block = &f.blocks[id];
            for (&param, arg) in block.params.iter().zip(frame.path.args.drain(..)) {
                frame.values[param] = Some(arg);
            }
            let term = block.terminator.as_ref().ok_or("unterminated block")?;
            let mut summary = false;
            if let Some((index, guard)) = mir::loops::header(block) {
                match self.counted_loop(program, f, id, &preds, frame, index, &guard, depth)? {
                    Counted::None => {}
                    Counted::Unrolled => summary = true,
                    Counted::Affine(a) => {
                        affine = Some(a);
                        summary = true;
                    }
                }
            }
            if !summary {
                for inst in &block.instructions {
                    self.instruction(program, f, frame, inst, depth)?;
                }
            }
            let edges: Vec<(usize, Vec<usize>)> = term
                .edges()
                .map(|(target, args)| (target, args.to_vec()))
                .collect();
            // Under a loop summary the header only fed the reduced branch.
            let cond = if !summary {
                match term {
                    Terminator::Branch { condition, .. } => Some(frame.value(*condition)?.clone()),
                    _ => None,
                }
            } else {
                None
            };
            if summary {
                if edges.len() > 1 {
                    self.edge(frame, &edges[1..], None, &mut incoming, &visited)?;
                }
            } else if let (Some(cond_term), Terminator::Branch { .. }) = (cond.as_ref(), term) {
                if let Some(div) = self.division(f, id, &preds, &edges) {
                    if !f.blocks[div].params.is_empty() {
                        return Err("unsupported division merge".into());
                    }
                    let mut next = frame.path.clone();
                    next.args = Vec::new();
                    incoming[div] = Some(next);
                    continue;
                }
                self.edge(frame, &edges, Some(cond_term), &mut incoming, &visited)?;
            } else {
                self.edge(frame, &edges, cond.as_ref(), &mut incoming, &visited)?;
            }
            match term {
                Terminator::Return { value } => {
                    frame.result = Term::Ite(
                        Box::new(frame.path.reach.clone()),
                        Box::new(frame.value(*value)?.clone()),
                        Box::new(std::mem::replace(&mut frame.result, Term::Const(0))),
                    );
                }
                Terminator::RuntimeError { .. } => return Err("reachable runtime error".into()),
                Terminator::Propagate => return Err("unsupported runtime exit".into()),
                Terminator::Jump { .. } | Terminator::Branch { .. } => {}
            }
        }
        if let Some(a) = affine {
            if bare_loop_result(&frame.result) {
                return Ok(Outcome::Affine(a));
            }
            return Err("loop result used after the loop".into());
        }
        if contains(&frame.result, &|t| matches!(t, Term::LoopResult)) {
            return Err("loop result used after the loop".into());
        }
        if contains(&frame.result, &|t| matches!(t, Term::Marker(_))) {
            return Err("internal marker leaked".into());
        }
        Ok(Outcome::Block(std::mem::replace(
            &mut frame.result,
            Term::Const(0),
        )))
    }

    fn edge(
        &mut self,
        frame: &Frame,
        edges: &[(usize, Vec<usize>)],
        cond: Option<&Term>,
        incoming: &mut Vec<Option<Flow>>,
        visited: &[bool],
    ) -> Result<(), String> {
        for (edge, (target, args)) in edges.iter().enumerate() {
            if visited[*target] {
                return Err("unsupported loop".into());
            }
            self.charge(1 + frame.path.locals.len() + args.len())?;
            let mut next = frame.path.clone();
            next.args = frame.args(args)?;
            if let Some(cond) = cond {
                // Branch conds are 0/1 words, so the taken edge ANDs the
                // condition into the path reachability.
                next.reach = if edge == 0 {
                    Term::Ite(
                        Box::new(cond.clone()),
                        Box::new(next.reach),
                        Box::new(Term::Const(0)),
                    )
                } else {
                    Term::Ite(
                        Box::new(cond.clone()),
                        Box::new(Term::Const(0)),
                        Box::new(next.reach),
                    )
                };
            }
            match &mut incoming[*target] {
                Some(old) => merge(&mut self.nodes, old, next)?,
                slot => *slot = Some(next),
            }
        }
        Ok(())
    }

    /// Recognizes Sang's division guard CFG and rewires the branch straight
    /// to the raw `Div`/`Rem` block. The exported `.sdiv`/`.srem` term traps
    /// exactly when the dropped guard edges would, so safety is preserved.
    fn division(
        &mut self,
        f: &MirFunction,
        block: usize,
        preds: &[Vec<usize>],
        edges: &[(usize, Vec<usize>)],
    ) -> Option<usize> {
        let (divisor, _) = eq_const(f, block, 0)?;
        let [(trap1, a1), (mid, _)] = edges else {
            return None;
        };
        if !is_trap(&f.blocks[*trap1], 1) || preds[*trap1] != [block] || !a1.is_empty() {
            return None;
        }
        let (dividend, _) = eq_const(f, *mid, i64::MIN)?;
        let (m2, d1) = branch_targets(f.blocks[*mid].terminator.as_ref()?)?;
        let (t2, d2) = branch_targets(f.blocks[m2].terminator.as_ref()?)?;
        if !is_trap(&f.blocks[t2], 2)
            || preds[t2] != [m2]
            || preds[m2] != [*mid]
            || d1 != d2
            || preds[d1].len() != 2
        {
            return None;
        }
        let (m2_operand, _) = eq_const(f, m2, MINUS_ONE)?;
        if m2_operand != divisor {
            return None;
        }
        let has_div = f.blocks[d1].instructions.iter().any(|inst| {
            matches!(
                inst,
                MirInst::Binary {
                    op: BinOp::Div | BinOp::Rem,
                    left,
                    right,
                    ..
                } if *left == dividend && *right == divisor
            )
        });
        if !has_div {
            return None;
        }
        Some(d1)
    }

    fn instruction(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        frame: &mut Frame,
        inst: &MirInst,
        depth: usize,
    ) -> Result<(), String> {
        self.charge(1)?;
        if let MirInst::LocalSet { local, value } = *inst {
            frame.path.locals[local] = Some(frame.value(value)?.clone());
            return Ok(());
        }
        let dst = inst.destination().ok_or("unsupported side effect")?;
        if !matches!(f.values[dst], Type::I64 | Type::Bool | Type::Unit) {
            return Err("unsupported value type".into());
        }
        let term = match *inst {
            MirInst::Const { value, .. } => Term::Const(value),
            MirInst::LocalGet { local, .. } => frame.local(local)?.clone(),
            MirInst::Unary {
                op: UnaryOp::Neg,
                value,
                ..
            } => match frame.value(value)? {
                Term::Const(c) => Term::Const(c.wrapping_neg()),
                t => Term::Neg(Box::new(t.clone())),
            },
            MirInst::Unary { .. } => return Err("unsupported conversion".into()),
            MirInst::Binary {
                op, left, right, ..
            } => {
                map_op(op)?;
                Term::Op(
                    op,
                    Box::new(frame.value(left)?.clone()),
                    Box::new(frame.value(right)?.clone()),
                )
            }
            MirInst::Arg { index, .. } => {
                let i = match frame.value(index)? {
                    Term::Const(i) if *i >= 0 => *i as usize,
                    _ => return Err("unsupported argument index".into()),
                };
                self.arg_slot(i)
            }
            MirInst::Call {
                ref function,
                ref args,
                ..
            } => {
                let callee = program
                    .functions
                    .iter()
                    .find(|g| g.name == *function)
                    .ok_or("unsupported external call")?;
                let out = self.function(program, callee, frame.args(args)?, depth + 1)?;
                match out {
                    Outcome::Block(term) => term,
                    Outcome::Affine(_) => {
                        return Err("affine loop inside a call is not exportable".into())
                    }
                }
            }
            _ => return Err("unsupported instruction".into()),
        };
        frame.values[dst] = Some(term);
        Ok(())
    }

    /// Handles `for i in start..bound`: small constant trip counts unroll,
    /// affine accumulators reduce to their closed form.
    fn counted_loop(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        header: usize,
        preds: &[Vec<usize>],
        frame: &mut Frame,
        index: usize,
        guard: &mir::loops::Guard,
        depth: usize,
    ) -> Result<Counted, String> {
        let body = &f.blocks[guard.body];
        if !matches!(body.terminator, Some(Terminator::Jump { target, .. }) if target == header)
            || preds[guard.body] != [header]
            || !body.params.is_empty()
            || !mir::loops::increments(body, index)
        {
            return Ok(Counted::None);
        }
        let bound = frame.value(guard.end)?.clone();
        let start = match frame.local(index)? {
            Term::Const(c) => *c,
            _ => return Err("unsupported loop start".into()),
        };
        let core = &body.instructions[..body.instructions.len() - 4];
        if core
            .iter()
            .any(|inst| matches!(inst, MirInst::LocalSet { local, .. } if *local == index))
        {
            return Err("loop counter reassigned".into());
        }
        if let Term::Const(end) = bound {
            if (0..=MAX_UNROLL).contains(&(end - start)) {
                for i in start..end {
                    frame.path.locals[index] = Some(Term::Const(i));
                    for inst in core {
                        self.instruction(program, f, frame, inst, depth)?;
                    }
                }
                frame.path.locals[index] = Some(Term::Const(start.max(end)));
                return Ok(Counted::Unrolled);
            }
        }
        let mut acc = None;
        for inst in core {
            match *inst {
                MirInst::LocalSet { local, .. } if acc.is_none_or(|a| a == local) => {
                    acc = Some(local)
                }
                MirInst::LocalGet { .. }
                | MirInst::Const { .. }
                | MirInst::Unary {
                    op: UnaryOp::Neg, ..
                }
                | MirInst::Binary {
                    op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                    ..
                } => {}
                _ => return Err("unsupported loop body".into()),
            }
        }
        let acc = acc.ok_or("unsupported loop mutation")?;
        if start != 0 || !matches!(f.locals[acc], Type::I64) {
            return Err("unsupported loop reduction".into());
        }
        let seed = frame.local(acc)?.clone();
        let (slope, offset) = self.linear_step(core, index, acc, frame)?;
        frame.path.locals[acc] = Some(Term::LoopResult);
        frame.path.locals[index] = Some(Term::Ite(
            Box::new(Term::Op(
                BinOp::Gt,
                Box::new(bound.clone()),
                Box::new(Term::Const(0)),
            )),
            Box::new(bound.clone()),
            Box::new(Term::Const(0)),
        ));
        Ok(Counted::Affine(Affine {
            seed,
            slope,
            offset,
            bound,
        }))
    }

    /// Recovers `acc' = acc + slope * i + offset` by marker interpretation.
    fn linear_step(
        &mut self,
        core: &[MirInst],
        index: usize,
        acc: usize,
        frame: &Frame,
    ) -> Result<(Term, Term), String> {
        let mut locals = frame.path.locals.clone();
        locals[index] = Some(Term::Marker("i"));
        locals[acc] = Some(Term::Marker("acc"));
        let mut values = frame.values.clone();
        let mut stepped: Option<Term> = None;
        for inst in core {
            if let MirInst::LocalSet { local, value } = *inst {
                if local != acc {
                    return Err("unsupported loop mutation".into());
                }
                stepped = Some(values[value].clone().ok_or("unsupported loop reduction")?);
                continue;
            }
            let dst = inst.destination().ok_or("unsupported loop body")?;
            let term = match *inst {
                MirInst::LocalGet { local, .. } => {
                    locals[local].clone().ok_or("uninitialized local")?
                }
                MirInst::Const { value, .. } => Term::Const(value),
                MirInst::Unary {
                    op: UnaryOp::Neg,
                    value,
                    ..
                } => {
                    let v = values[value].clone().ok_or("unsupported loop reduction")?;
                    match v {
                        Term::Const(c) => Term::Const(c.wrapping_neg()),
                        other => Term::Neg(Box::new(other)),
                    }
                }
                MirInst::Binary {
                    op, left, right, ..
                } => {
                    map_op(op)?;
                    let a = values[left].clone().ok_or("unsupported loop reduction")?;
                    let b = values[right].clone().ok_or("unsupported loop reduction")?;
                    if op == BinOp::Sub {
                        Term::Op(BinOp::Add, Box::new(a), Box::new(Term::Neg(Box::new(b))))
                    } else {
                        Term::Op(op, Box::new(a), Box::new(b))
                    }
                }
                _ => return Err("unsupported loop body".into()),
            };
            values[dst] = Some(term);
        }
        let stepped = stepped.ok_or("unsupported loop mutation")?;
        linear(&stepped)
    }
}

fn merge(nodes: &mut usize, old: &mut Flow, new: Flow) -> Result<(), String> {
    *nodes += 1;
    if *nodes > MAX_NODES {
        return Err("export budget exceeded".into());
    }
    let select = |a: &mut Term, b: &Term| {
        if *a != *b {
            *a = Term::Ite(
                Box::new(new.reach.clone()),
                Box::new(b.clone()),
                Box::new(std::mem::replace(a, Term::Const(0))),
            );
        }
    };
    for (a, b) in old.args.iter_mut().zip(&new.args) {
        select(a, b);
    }
    for (a, b) in old.locals.iter_mut().zip(&new.locals) {
        if let (Some(x), Some(y)) = (&mut *a, b) {
            select(x, y);
        } else {
            *a = None;
        }
    }
    old.reach = Term::Op(
        BinOp::BitOr,
        Box::new(std::mem::replace(&mut old.reach, Term::Const(0))),
        Box::new(new.reach),
    );
    Ok(())
}

fn is_trap(block: &MirBlock, code: i64) -> bool {
    block.instructions.is_empty()
        && matches!(block.terminator, Some(Terminator::RuntimeError { code: c }) if c == code)
}

fn branch_targets(term: &Terminator) -> Option<(usize, usize)> {
    match term {
        Terminator::Branch {
            then_target,
            else_target,
            ..
        } => Some((*then_target, *else_target)),
        _ => None,
    }
}

/// Returns the non-constant operand when the block's branch tests `x == k`.
fn eq_const(f: &MirFunction, block: usize, k: i64) -> Option<(usize, usize)> {
    let Some(Terminator::Branch { condition, .. }) = f.blocks[block].terminator else {
        return None;
    };
    let defs: Vec<&MirInst> = f.blocks[block]
        .instructions
        .iter()
        .filter(|inst| inst.destination() == Some(condition))
        .collect();
    let [MirInst::Binary {
        op: BinOp::Eq,
        left,
        right,
        ..
    }] = defs.as_slice()
    else {
        return None;
    };
    let const_val = |id: usize| {
        f.blocks[block]
            .instructions
            .iter()
            .find_map(|inst| match inst {
                MirInst::Const { dst, value } if *dst == id => Some(*value),
                _ => None,
            })
    };
    match (const_val(*left), const_val(*right)) {
        (Some(c), None) if c == k => Some((*right, *left)),
        (None, Some(c)) if c == k => Some((*left, *right)),
        _ => None,
    }
}

/// Only a bare loop result (possibly behind the exit reach ite) certifies.
fn bare_loop_result(result: &Term) -> bool {
    match result {
        Term::LoopResult => true,
        Term::Ite(r, y, n) => {
            !contains(r, &|t| matches!(t, Term::LoopResult))
                && matches!(&**y, Term::LoopResult)
                && matches!(&**n, Term::Const(0) | Term::LoopResult)
        }
        _ => false,
    }
}

fn tainted(t: &Term) -> bool {
    contains(t, &|u| {
        matches!(
            u,
            Term::Marker("i") | Term::Marker("acc") | Term::LoopResult
        )
    })
}

/// Splits `acc + k1 * i + k2` into `(k1, k2)`; rejects nonlinear bodies.
fn linear(term: &Term) -> Result<(Term, Term), String> {
    let mut slope: Option<Term> = None;
    let mut offset: Option<Term> = None;
    let mut accs = 0;
    collect_linear(term, &mut slope, &mut offset, &mut accs)?;
    if accs != 1 {
        return Err("unsupported loop reduction".into());
    }
    Ok((
        slope.unwrap_or(Term::Const(0)),
        offset.unwrap_or(Term::Const(0)),
    ))
}

fn push_term(slot: &mut Option<Term>, t: &Term) {
    *slot = Some(match slot.take() {
        Some(s) => Term::Op(BinOp::Add, Box::new(s), Box::new(t.clone())),
        None => t.clone(),
    });
}

fn collect_linear(
    t: &Term,
    slope: &mut Option<Term>,
    offset: &mut Option<Term>,
    accs: &mut usize,
) -> Result<(), String> {
    match t {
        Term::Op(BinOp::Add, a, b) => {
            collect_linear(a, slope, offset, accs)?;
            collect_linear(b, slope, offset, accs)
        }
        Term::Marker("acc") => {
            *accs += 1;
            Ok(())
        }
        Term::Op(BinOp::Mul, a, b) => {
            if matches!(&**a, Term::Marker("i")) && !tainted(b) {
                push_term(slope, b);
                return Ok(());
            }
            if matches!(&**b, Term::Marker("i")) && !tainted(a) {
                push_term(slope, a);
                return Ok(());
            }
            Err("unsupported loop reduction".into())
        }
        Term::Neg(inner) => {
            if matches!(&**inner, Term::Marker("i")) {
                push_term(slope, &Term::Const(-1));
                return Ok(());
            }
            if !tainted(inner) {
                push_term(offset, t);
                return Ok(());
            }
            Err("unsupported loop reduction".into())
        }
        // A bare index read contributes slope 1 (`s += i`).
        Term::Marker("i") => {
            push_term(slope, &Term::Const(1));
            Ok(())
        }
        t => {
            if tainted(t) {
                return Err("unsupported loop reduction".into());
            }
            push_term(offset, t);
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Fail-closed division analysis: mirrors what the emitted proof decodes.
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Facts {
    polarities: Vec<(Term, bool)>,
    ne_zero: Vec<Term>,
    ne_m1: Vec<Term>,
    eq_zero: Vec<Term>,
    eq_m1: Vec<Term>,
    pos: Vec<Term>,
    neg: Vec<Term>,
}

impl Facts {
    fn push_unique(list: &mut Vec<Term>, t: &Term) {
        if !list.contains(t) {
            list.push(t.clone());
        }
    }

    fn polarity(&self, cond: &Term) -> Option<bool> {
        self.polarities
            .iter()
            .find(|(t, _)| t == cond)
            .map(|(_, b)| *b)
    }

    fn provable(&self, divisor: &Term) -> bool {
        match divisor {
            Term::Const(k) => *k != 0 && *k != MINUS_ONE,
            Term::Ref(_) | Term::Neg(_) => {
                self.ne_zero.iter().any(|t| t == divisor) && self.ne_m1.iter().any(|t| t == divisor)
            }
            Term::Ite(_, y, n) => self.provable(y) && self.provable(n),
            _ => false,
        }
    }

    /// Records the facts one decided branch condition implies.
    fn atom(&mut self, cond: &Term, high: bool) {
        self.polarities.push((cond.clone(), high));
        let Term::Op(op, a, b) = cond else { return };
        let positive_side = matches!(
            (*op, a.as_ref(), b.as_ref()),
            (BinOp::Gt, _, Term::Const(0)) | (BinOp::Lt, Term::Const(0), _)
        );
        let negative_side = matches!(
            (*op, a.as_ref(), b.as_ref()),
            (BinOp::Lt, _, Term::Const(0)) | (BinOp::Gt, Term::Const(0), _)
        );
        if high && positive_side {
            let x = if matches!(b.as_ref(), Term::Const(0)) {
                a
            } else {
                b
            };
            Self::push_unique(&mut self.pos, x);
            Self::push_unique(&mut self.ne_zero, x);
            Self::push_unique(&mut self.ne_m1, x);
            return;
        }
        if high && negative_side {
            let x = if matches!(b.as_ref(), Term::Const(0)) {
                a
            } else {
                b
            };
            Self::push_unique(&mut self.neg, x);
            Self::push_unique(&mut self.ne_zero, x);
            return;
        }
        let (x, k) = match (op, a.as_ref(), b.as_ref()) {
            (BinOp::Ne, x, Term::Const(k)) => (x, *k),
            (BinOp::Ne, Term::Const(k), x) => (x, *k),
            (BinOp::Eq, x, Term::Const(k)) => (x, *k),
            (BinOp::Eq, Term::Const(k), x) => (x, *k),
            _ => return,
        };
        let ne = matches!(op, BinOp::Ne);
        let (yes_list, no_list) = match (k, ne) {
            (0, true) => (&mut self.ne_zero, &mut self.eq_zero),
            (0, false) => (&mut self.eq_zero, &mut self.ne_zero),
            (-1, true) => (&mut self.ne_m1, &mut self.eq_m1),
            (-1, false) => (&mut self.eq_m1, &mut self.ne_m1),
            _ => return,
        };
        if high {
            Self::push_unique(yes_list, x);
        } else {
            Self::push_unique(no_list, x);
        }
    }
}

/// Evaluates a branch condition under the decided polarities.
fn eval_cond(cond: &Term, facts: &Facts) -> Option<bool> {
    if let Some(b) = facts.polarity(cond) {
        return Some(b);
    }
    match cond {
        Term::Const(k) => Some(*k != 0),
        Term::Op(BinOp::BitOr, a, b) => match (eval_cond(a, facts), eval_cond(b, facts)) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        Term::Ite(c, y, n) => match eval_cond(c, facts) {
            Some(true) => eval_cond(y, facts),
            Some(false) => eval_cond(n, facts),
            None => None,
        },
        _ => None,
    }
}

/// Picks the taken branches the decided polarities determine.
fn resolve(term: &Term, facts: &Facts) -> Term {
    match term {
        Term::Ite(c, y, n) => match eval_cond(c, facts) {
            Some(true) => resolve(y, facts),
            Some(false) => resolve(n, facts),
            None => Term::Ite(
                Box::new(resolve(c, facts)),
                Box::new(resolve(y, facts)),
                Box::new(resolve(n, facts)),
            ),
        },
        Term::Op(op, a, b) => Term::Op(
            *op,
            Box::new(resolve(a, facts)),
            Box::new(resolve(b, facts)),
        ),
        Term::Neg(a) => Term::Neg(Box::new(resolve(a, facts))),
        t => t.clone(),
    }
}

fn obligations_ok(term: &Term, facts: &Facts) -> bool {
    match term {
        Term::Ite(_, y, n) => obligations_ok(y, facts) && obligations_ok(n, facts),
        Term::Op(op, a, b) => {
            obligations_ok(a, facts)
                && obligations_ok(b, facts)
                && (!is_div(*op) || facts.provable(b))
        }
        Term::Neg(a) => obligations_ok(a, facts),
        _ => true,
    }
}

/// Mirrors the emitted proof: one leaf check per polarity combination.
fn divisions_provable(body: &Term, atoms: &[Term]) -> bool {
    for mask in 0u32..(1u32 << atoms.len()) {
        let mut facts = Facts::default();
        for (i, atom) in atoms.iter().enumerate() {
            facts.atom(atom, mask & (1 << i) != 0);
        }
        let resolved = resolve(body, &facts);
        if !obligations_ok(&resolved, &facts) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Lean rendering. Value renderings must match the elaborated certificate.
// ---------------------------------------------------------------------------

fn ident(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        out.insert(0, 'f');
    }
    out
}

fn lean_op(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "add",
        BinOp::Sub => "sub",
        BinOp::Mul => "mul",
        BinOp::BitAnd => "bitAnd",
        BinOp::BitOr => "bitOr",
        BinOp::BitXor => "bitXor",
        BinOp::Eq => "eq",
        BinOp::Ne => "ne",
        BinOp::Lt => "slt",
        BinOp::Le => "sle",
        BinOp::Gt => "sgt",
        BinOp::Ge => "sge",
        BinOp::Div => "sdiv",
        BinOp::Rem => "srem",
        BinOp::And | BinOp::Or => "and",
    }
}

fn word(k: i64) -> String {
    format!("({} : Word)", k as u64)
}

fn render(term: &Term, depth: usize) -> String {
    let pad = "  ".repeat(depth + 1);
    match term {
        Term::Const(k) => format!("(.const {})", word(*k)),
        Term::Ref(i) => format!("(.ref {i})"),
        Term::Neg(a) => format!("(.unary .neg {})", render(a, depth)),
        Term::Op(op, a, b) => format!(
            "(.binary .{} {} {})",
            lean_op(*op),
            render(a, depth),
            render(b, depth)
        ),
        Term::Ite(c, y, n) => format!(
            "(.ite {}\n{pad}{}\n{pad}{})",
            render(c, depth),
            render(y, depth + 1),
            render(n, depth + 1),
            pad = pad
        ),
        Term::Marker(_) | Term::LoopResult => unreachable!("marker outside interpretation"),
    }
}

/// Renders a term's value as it appears after `Expr.check` unfolds.
fn value(term: &Term) -> String {
    match term {
        Term::Const(k) => word(*k),
        Term::Ref(i) => format!("(env {i})"),
        Term::Op(op, a, b) => format!("(BinOp.{}.value {} {})", lean_op(*op), value(a), value(b)),
        Term::Neg(a) => format!("(UnOp.eval UnOp.neg {})", value(a)),
        Term::Ite(..) | Term::Marker(_) | Term::LoopResult => String::new(),
    }
}

/// Branch conditions the emitted proof case-splits on, in walk order.
fn atoms(term: &Term) -> Vec<Term> {
    let mut items = Vec::new();
    collect_atoms(term, &mut items);
    items
}

fn collect_atoms(term: &Term, out: &mut Vec<Term>) {
    match term {
        Term::Ite(c, y, n) => {
            collect_cond_atoms(c, out);
            collect_atoms(y, out);
            collect_atoms(n, out);
        }
        Term::Op(_, a, b) => {
            collect_atoms(a, out);
            collect_atoms(b, out);
        }
        Term::Neg(a) => collect_atoms(a, out),
        _ => {}
    }
}

/// Collects the leaf conditions inside an ite condition subtree: merged
/// short-circuit values also decide branches, so all need a case split.
fn collect_cond_atoms(term: &Term, out: &mut Vec<Term>) {
    match term {
        Term::Ite(c, y, n) => {
            match c.as_ref() {
                // Chain nodes resolve once their leaves are decided.
                Term::Ite(..) => collect_cond_atoms(c, out),
                t => push_cond_atom(t, out),
            }
            collect_cond_branch(y, out);
            collect_cond_branch(n, out);
        }
        // bitOr merges reach flags; its operands stay conditions.
        Term::Op(BinOp::BitOr, a, b) => {
            collect_cond_branch(a, out);
            collect_cond_branch(b, out);
        }
        t => push_cond_atom(t, out),
    }
}

/// A short-circuit chain also decides on its branch terms.
fn collect_cond_branch(term: &Term, out: &mut Vec<Term>) {
    match term {
        Term::Ite(..) | Term::Op(BinOp::BitOr, _, _) => collect_cond_atoms(term, out),
        Term::Const(_) => {}
        t => push_cond_atom(t, out),
    }
}

fn push_cond_atom(t: &Term, out: &mut Vec<Term>) {
    if !matches!(t, Term::Const(_) | Term::Marker(_) | Term::LoopResult) && !out.contains(t) {
        out.push(t.clone());
    }
}

/// Atoms must spell exactly as the unfolded `check` prints them.
fn spellable(term: &Term) -> bool {
    match term {
        Term::Const(_) | Term::Ref(_) => true,
        Term::Op(_, a, b) => spellable(a) && spellable(b),
        Term::Neg(a) => spellable(a),
        _ => false,
    }
}

const DECODE_LEMMAS: &str = r#"private theorem bw_ne_zero {b : Bool} :
    ¬(BitVec.setWidth 64 (BitVec.ofBool b) = (0#64 : Word)) ↔ b = true := by
  cases b <;> simp
private theorem bw_eq_zero {b : Bool} :
    (BitVec.setWidth 64 (BitVec.ofBool b) = (0#64 : Word)) ↔ b = false := by
  cases b <;> simp
private theorem bne_ne {x y : Word} : (BinOp.ne.value x y ≠ 0) ↔ (x ≠ y) := by
  by_cases hb : x = y
  · simp [BinOp.value, Sang.boolWord, hb]
  · have hb' : (x != y) = true := by simp [hb]
    simp [BinOp.value, Sang.boolWord, hb', hb]
private theorem bne_eq {x y : Word} : (BinOp.ne.value x y = 0) ↔ (x = y) := by
  by_cases hb : x = y
  · simp [BinOp.value, Sang.boolWord, hb]
  · have hb' : (x != y) = true := by simp [hb]
    simp [BinOp.value, Sang.boolWord, hb', hb]
private theorem beq_true {x y : Word} : (BinOp.eq.value x y ≠ 0) ↔ (x = y) := by
  by_cases hb : x = y
  · simp [BinOp.value, Sang.boolWord, hb]
  · have hb' : (x == y) = false := by simp [hb]
    simp [BinOp.value, Sang.boolWord, hb', hb]
private theorem beq_false {x y : Word} : (BinOp.eq.value x y = 0) ↔ (x ≠ y) := by
  by_cases hb : x = y
  · simp [BinOp.value, Sang.boolWord, hb]
  · have hb' : (x == y) = false := by simp [hb]
    simp [BinOp.value, Sang.boolWord, hb', hb]

"#;

fn certificate(program: &MirProgram, f: &MirFunction) -> Result<(String, String), String> {
    let mut ctx = Ctx {
        args: HashMap::new(),
        slots: f.params.len(),
        nodes: 0,
    };
    let entry: Vec<Term> = (0..f.params.len()).map(Term::Ref).collect();
    match ctx.function(program, f, entry, 0)? {
        Outcome::Affine(a) => affine_certificate(f, ctx.slots, &a),
        Outcome::Block(body) => block_certificate(f, ctx.slots, &body),
    }
}

fn block_certificate(f: &MirFunction, env: usize, body: &Term) -> Result<(String, String), String> {
    let atoms = atoms(body);
    for atom in &atoms {
        if !spellable(atom) {
            return Err("branch condition is not exportable".into());
        }
    }
    if atoms.len() > 8 {
        return Err("too many branch conditions".into());
    }
    if !divisions_provable(body, &atoms) {
        return Err("division guard is not exportable".into());
    }
    let mut divisors = Vec::new();
    collect_const_divisors(body, &mut divisors);
    let nm = ident(&f.name);
    let mut text = String::new();
    let _ = writeln!(text, "import Sang.VCGen\nimport Sang.Audit\n");
    let _ = writeln!(
        text,
        "/- Safety certificate for `{}`, emitted by sangc. -/",
        f.name
    );
    let _ = writeln!(text, "namespace Cert_{nm}\nopen Sang\n");
    if !atoms.is_empty() {
        text.push_str(DECODE_LEMMAS);
        for k in &divisors {
            let _ = writeln!(
                text,
                "private theorem div_ok_{k} :\n\
                 \x20   (({k}#64 : Word) ≠ (0#64 : Word)) ∧\n\
                 \x20   ¬(({k}#64 : Word) = (18446744073709551615#64 : Word)) := by decide\n",
                k = *k as u64
            );
        }
    }
    let _ = writeln!(text, "def {nm}_body : Expr {env} :=\n  {}", render(body, 1));
    let _ = writeln!(
        text,
        "\ntheorem {nm}_cond (env : Env {env}) : ({nm}_body.check env).2 := by"
    );
    let _ = writeln!(text, "  unfold {nm}_body");
    text.push_str("  simp only [Expr.check, BinOp.safe]\n");
    if !atoms.is_empty() {
        for (i, atom) in atoms.iter().enumerate() {
            let _ = writeln!(text, "  by_cases h{i} : {} = (0 : Word)", value(atom));
            if i + 1 < atoms.len() {
                text.push_str("    <;>\n");
            } else {
                text.push_str("    <;>\n");
            }
        }
        let names: Vec<String> = (0..atoms.len()).map(|i| format!("h{i}")).collect();
        let _ = writeln!(
            text,
            "  all_goals simp only [{}, ite_true, ite_false]",
            names.join(", ")
        );
        text.push_str(
            "  all_goals simp_all [BinOp.checked, BinOp.value, Sang.boolWord, bw_ne_zero,\n    bw_eq_zero, bne_ne, bne_eq, beq_true, beq_false, BitVec.slt_eq_decide]\n",
        );
    } else {
        text.push_str("  all_goals simp_all [BinOp.checked, BinOp.value, Sang.boolWord]\n");
    }
    let _ = write!(
        text,
        r#"
theorem {nm}_safe (env : Env {env}) (fuel : Nat) (hfuel : {nm}_body.depth ≤ fuel) :
    ∃ value, {nm}_body.eval env fuel = EvalResult.ok value := by
  have hvc : {nm}_body.vc env (fun _ => True) := ⟨{nm}_cond env, trivial⟩
  rcases {nm}_body.vc_sound env fuel hvc with ⟨value, hval, _⟩ | ⟨hout, hlt⟩
  · exact ⟨value, hval⟩
  · exact absurd hlt (Nat.not_lt.mpr hfuel)

#audit_axioms {nm}_cond
#audit_axioms {nm}_safe

end Cert_{nm}
"#
    );
    Ok((format!("{nm}.lean"), text))
}

fn collect_const_divisors(term: &Term, out: &mut Vec<i64>) {
    match term {
        Term::Ite(c, y, n) => {
            collect_const_divisors(c, out);
            collect_const_divisors(y, out);
            collect_const_divisors(n, out);
        }
        Term::Op(op, a, b) => {
            collect_const_divisors(a, out);
            collect_const_divisors(b, out);
            if is_div(*op) {
                if let Term::Const(k) = b.as_ref() {
                    if !out.contains(k) {
                        out.push(*k);
                    }
                }
            }
        }
        Term::Neg(a) => collect_const_divisors(a, out),
        _ => {}
    }
}

fn affine_certificate(f: &MirFunction, env: usize, a: &Affine) -> Result<(String, String), String> {
    for term in [&a.seed, &a.slope, &a.offset, &a.bound] {
        if contains(term, &|t| {
            matches!(t, Term::Op(op, _, _) if is_div(*op) || is_cmp(*op))
                || matches!(t, Term::Ite(..))
        }) {
            return Err("affine prologue is not exportable".into());
        }
    }
    let nm = ident(&f.name);
    let mut text = String::new();
    let _ = writeln!(
        text,
        "import Sang.VCGen\nimport Sang.Affine\nimport Sang.Audit\n"
    );
    let _ = writeln!(
        text,
        "/- Affine closed-form certificate for `{}`, emitted by sangc. -/",
        f.name
    );
    let _ = writeln!(text, "namespace Cert_{nm}\nopen Sang\n");
    let _ = writeln!(
        text,
        "def {nm}_seed : Expr {env} :=\n  {}",
        render(&a.seed, 1)
    );
    let _ = writeln!(
        text,
        "def {nm}_slope : Expr {env} :=\n  {}",
        render(&a.slope, 1)
    );
    let _ = writeln!(
        text,
        "def {nm}_offset : Expr {env} :=\n  {}",
        render(&a.offset, 1)
    );
    let _ = writeln!(
        text,
        "def {nm}_bound : Expr {env} :=\n  {}",
        render(&a.bound, 1)
    );
    let _ = writeln!(
        text,
        "def {nm}_step : Expr 4 :=\n  .binary .add (.ref 0) (.binary .add (.binary .mul (.ref 2) (.ref 1)) (.ref 3))"
    );
    let _ = write!(
        text,
        r#"
theorem {nm}_step_cond (env : Env 4) : ({nm}_step.check env).2 := by
  simp [{nm}_step, Expr.check, BinOp.safe, BinOp.checked]

theorem {nm}_step_safe (env : Env 4) (fuel : Nat) (hfuel : {nm}_step.depth ≤ fuel) :
    ∃ value, {nm}_step.eval env fuel = EvalResult.ok value := by
  have hvc : {nm}_step.vc env (fun _ => True) := ⟨{nm}_step_cond env, trivial⟩
  rcases {nm}_step.vc_sound env fuel hvc with ⟨value, hval, _⟩ | ⟨hout, hlt⟩
  · exact ⟨value, hval⟩
  · exact absurd hlt (Nat.not_lt.mpr hfuel)

def {nm}_value (env : Env {env}) : Word :=
  if ({nm}_bound.check env).1.toInt ≤ 0 then ({nm}_seed.check env).1
  else ({nm}_seed.check env).1 + ({nm}_slope.check env).1 * Affine.triangular
      ({nm}_bound.check env).1 + ({nm}_offset.check env).1 * ({nm}_bound.check env).1

theorem {nm}_value_eq_run (env : Env {env}) :
    {nm}_value env = Affine.run ({nm}_seed.check env).1 ({nm}_slope.check env).1
      ({nm}_offset.check env).1 ({nm}_bound.check env).1.toInt.toNat := by
  have h := Affine.signed_closed_form ({nm}_seed.check env).1 ({nm}_slope.check env).1
    ({nm}_offset.check env).1 ({nm}_bound.check env).1
  unfold Affine.guardedClosedForm at h
  unfold {nm}_value
  by_cases hn : ({nm}_bound.check env).1.toInt ≤ 0
  · simp only [hn, ite_true] at h ⊢
    have hz : ({nm}_bound.check env).1.toInt.toNat = 0 := Int.toNat_eq_zero.mpr hn
    simp only [hz] at h ⊢
    exact EvalResult.ok.inj h
  · simp only [hn, ite_false] at h ⊢
    have msb : ({nm}_bound.check env).1.msb = false := by
      rw [BitVec.msb_eq_toInt]
      exact decide_eq_false (by omega)
    rw [Affine.triangular_signed_eq ({nm}_bound.check env).1 msb] at h
    simp only [EvalResult.bind] at h
    exact EvalResult.ok.inj h

#audit_axioms {nm}_step_safe
#audit_axioms {nm}_value_eq_run

end Cert_{nm}
"#,
        env = env
    );
    Ok((format!("{nm}.lean"), text))
}
