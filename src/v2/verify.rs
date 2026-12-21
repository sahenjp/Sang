//! Checks integer MIR safety and optimizer equivalence over all scalar inputs.
//! Literal arg indices denote supplied, well-formed i64 arguments.

use super::hir::{HirProgram, Type};
use super::json::escape;
use super::mir::{self, MirFunction, MirInst, MirProgram, Terminator};
use super::syntax::{BinOp, UnaryOp};
use std::fmt::Write;

pub mod export;
mod solver;

#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    Verified,
    Counterexample(String),
    Unknown(String),
}

#[derive(Debug)]
pub struct Check {
    pub function: String,
    pub kind: &'static str,
    pub verdict: Verdict,
}

impl Check {
    fn fields(&self) -> (&str, &str) {
        match &self.verdict {
            Verdict::Verified => ("verified", ""),
            Verdict::Counterexample(model) => ("counterexample", model),
            Verdict::Unknown(reason) => ("unknown", reason),
        }
    }
}

pub fn format_report(checks: &[Check], json: bool) -> String {
    let mut rows = Vec::new();
    for check in checks {
        let (verdict, detail) = check.fields();
        let Check { function, kind, .. } = check;
        rows.push(if json {
            format!(
                r#"{{"function":"{}","kind":"{kind}","verdict":"{verdict}","detail":"{}"}}"#,
                escape(function),
                escape(detail)
            )
        } else {
            format!("{function} {kind}: {verdict} {detail}")
                .trim_end()
                .to_owned()
        });
    }
    if json {
        let ok = verified(checks);
        format!(
            r#"{{"ok":{ok},"diagnostics":[],"checks":[{}]}}"#,
            rows.join(",")
        )
    } else {
        rows.join("\n")
    }
}

pub fn verified(checks: &[Check]) -> bool {
    !checks.is_empty() && checks.iter().all(|c| c.verdict == Verdict::Verified)
}

/// Checks source MIR and optionally compares it with validated optimized MIR.
pub fn check(hir: &HirProgram, optimized: Option<&MirProgram>) -> super::error::Result<Vec<Check>> {
    // Debug lowering keeps the original CFG and skips fusion and optimization.
    let original = mir::build_with_debug(hir, true)?;
    let mut checks = Vec::new();
    for f in &original.functions {
        let run = |post| query(&original, f, post).unwrap_or_else(Verdict::Unknown);
        checks.push(Check {
            function: f.name.clone(),
            kind: "safety",
            verdict: run(None),
        });
        if let Some(post) = optimized {
            checks.push(Check {
                function: f.name.clone(),
                kind: "opt-check",
                verdict: run(Some(post)),
            });
        }
    }
    if checks.is_empty() {
        checks.push(Check {
            function: String::new(),
            kind: "safety",
            verdict: Verdict::Unknown("no functions".into()),
        });
    }
    Ok(checks)
}

type Result<T> = std::result::Result<T, String>;
const WORD: &str = "(_ BitVec 64)";
const ZERO: &str = "#x0000000000000000";
const ONE: &str = "#x0000000000000001";
const TWO: &str = "#x0000000000000002";

fn literal(n: i64) -> String {
    format!("#x{n:016x}")
}

fn as_literal(term: &str) -> Option<i64> {
    u64::from_str_radix(term.strip_prefix("#x")?, 16)
        .ok()
        .map(|v| v as i64)
}

fn query(program: &MirProgram, f: &MirFunction, post: Option<&MirProgram>) -> Result<Verdict> {
    let mut smt = Encoder {
        script: "(set-logic QF_BV)\n".into(),
        next: 0,
        inputs: Vec::new(),
        budget: 100_000,
        lemmas: Vec::new(),
    };
    for (i, ty) in f.params.iter().enumerate() {
        let name = format!("p{i}");
        smt.input(&name);
        if *ty == Type::Bool {
            writeln!(smt.script, "(assert (bvule {name} {ONE}))").unwrap();
        }
    }
    let args = smt.inputs.clone();
    let before = smt.function(program, f, args.clone(), 0)?;
    let mut observe = vec![("trap", before.trap.as_str())];
    if let Some(post) = post {
        let other = post
            .functions
            .iter()
            .find(|g| g.name == f.name)
            .ok_or("missing optimized function")?;
        if f.params != other.params || f.return_type != other.return_type {
            return Err("changed signature".into());
        }
        let after = smt.function(post, other, args, 0)?;
        observe.extend([
            ("value", before.value.as_str()),
            ("post_trap", after.trap.as_str()),
            ("post_value", after.value.as_str()),
        ]);
        let property = format!(
            "(or (distinct trap post_trap) (and (= trap {ZERO}) (distinct value post_value)))"
        );
        smt.solve(&property, &observe)
    } else {
        smt.solve(&format!("(distinct trap {ZERO})"), &observe)
    }
}

struct Encoder {
    script: String,
    next: usize,
    inputs: Vec<String>,
    budget: usize,
    lemmas: Vec<String>,
}

struct Outcome {
    trap: String,
    value: String,
}

#[derive(Clone)]
struct Path {
    reach: String,
    locals: Vec<Option<String>>,
    args: Vec<String>,
}

struct Frame {
    values: Vec<Option<String>>,
    path: Path,
    result: Outcome,
}

impl Frame {
    fn value(&self, id: usize) -> Result<&str> {
        self.values[id]
            .as_deref()
            .ok_or_else(|| "undefined SSA value".into())
    }

    fn local(&self, id: usize) -> Result<&str> {
        self.path.locals[id]
            .as_deref()
            .ok_or_else(|| "uninitialized local".into())
    }

    fn args(&self, ids: &[usize]) -> Result<Vec<String>> {
        ids.iter()
            .map(|&id| self.value(id).map(str::to_owned))
            .collect()
    }

    fn trap(&mut self, smt: &mut Encoder, code: &str) {
        // Total SMT operations may continue after a trap. Only the first error is observable.
        self.result.trap = smt.word(format!(
            "(ite (and {} (= {} {ZERO})) {code} {})",
            self.path.reach, self.result.trap, self.result.trap
        ));
    }
}

impl Encoder {
    fn solve(mut self, bad: &str, observe: &[(&str, &str)]) -> Result<Verdict> {
        if !self.lemmas.is_empty() {
            let lemma = format!("(or {})", self.lemmas.join(" "));
            if solver::solve(&self.script, &lemma, &[])?.is_some() {
                return Err("loop update is not affine".into());
            }
        }
        let inputs = self.inputs.len();
        for (name, term) in observe {
            writeln!(self.script, "(define-fun {name} () {WORD} {term})").unwrap();
            self.inputs.push(name.to_string());
        }
        let Some(model) = solver::solve(&self.script, bad, &self.inputs)? else {
            return Ok(Verdict::Verified);
        };
        let violates = match &model[inputs..] {
            [1 | 2] => true,
            [a, x, b, y] if (0..=2).contains(a) && (0..=2).contains(b) => {
                a != b || (*a == 0 && x != y)
            }
            _ => false,
        };
        if !violates {
            return Err("inconsistent z3 model".into());
        }
        let mut fields = Vec::new();
        let mut trapped = false;
        for (name, value) in self.inputs.iter().zip(model) {
            match name.as_str() {
                "trap" | "post_trap" => trapped = value != 0,
                "value" | "post_value" if trapped => continue,
                _ => {}
            }
            let detail = match (name.as_str(), value) {
                ("trap" | "post_trap", 1) => "division by zero".into(),
                ("trap" | "post_trap", 2) => "signed division overflow".into(),
                _ => value.to_string(),
            };
            fields.push(format!("{name}={detail}"));
        }
        Ok(Verdict::Counterexample(fields.join(", ")))
    }

    fn input(&mut self, name: &str) {
        if !self.inputs.iter().any(|n| n == name) {
            writeln!(self.script, "(declare-const {name} {WORD})").unwrap();
            self.inputs.push(name.into());
        }
    }

    fn define(&mut self, sort: &str, term: String) -> String {
        self.next += 1;
        let name = format!("t{}", self.next);
        writeln!(self.script, "(define-fun {name} () {sort} {term})").unwrap();
        name
    }

    fn word(&mut self, term: String) -> String {
        self.define(WORD, term)
    }

    fn charge(&mut self, cost: usize) -> Result<()> {
        self.budget = self
            .budget
            .checked_sub(cost)
            .ok_or("encoding budget exceeded")?;
        Ok(())
    }

    fn merge(&mut self, old: &mut Path, new: Path) {
        let mut select = |a: &mut String, b: String| {
            if *a != b {
                *a = self.word(format!("(ite {} {b} {a})", new.reach));
            }
        };
        for (a, b) in old.args.iter_mut().zip(new.args) {
            select(a, b);
        }
        for (a, b) in old.locals.iter_mut().zip(new.locals) {
            if let (Some(x), Some(y)) = (&mut *a, b) {
                select(x, y);
            } else {
                *a = None;
            }
        }
        old.reach = self.define("Bool", format!("(or {} {})", old.reach, new.reach));
    }

    fn function(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        args: Vec<String>,
        depth: usize,
    ) -> Result<Outcome> {
        if f.blocks.is_empty() || f.blocks[0].params.len() != args.len() {
            return Err("invalid function entry".into());
        }
        if depth >= 32 {
            return Err("recursive or deep call".into());
        }
        if !f
            .params
            .iter()
            .chain([&f.return_type])
            .all(|ty| matches!(ty, Type::I64 | Type::Bool | Type::Unit))
        {
            return Err("unsupported signature".into());
        }
        self.charge(f.values.len() + f.blocks.len())?;
        let (_, preds, order) = mir::cfg::compute_cfg(f);
        let mut incoming = vec![None; f.blocks.len()];
        let mut visited = vec![false; f.blocks.len()];
        let mut frame = Frame {
            values: vec![None; f.values.len()],
            path: Path {
                reach: "true".into(),
                locals: vec![None; f.locals.len()],
                args,
            },
            result: Outcome {
                trap: ZERO.into(),
                value: ZERO.into(),
            },
        };
        incoming[0] = Some(frame.path.clone());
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
            let summary = self.counted_loop(program, f, id, &preds, &mut frame, depth)?;
            if !summary {
                for inst in &block.instructions {
                    self.instruction(program, f, &mut frame, inst, depth)?;
                }
            }
            match term {
                Terminator::Return { value } => {
                    frame.result.value = self.word(format!(
                        "(ite {} {} {})",
                        frame.path.reach,
                        frame.value(*value)?,
                        frame.result.value
                    ));
                }
                Terminator::RuntimeError {
                    code: code @ (1 | 2),
                } => frame.trap(self, &literal(*code)),
                Terminator::RuntimeError { .. } | Terminator::Propagate => {
                    return Err("unsupported runtime exit".into())
                }
                Terminator::Jump { .. } | Terminator::Branch { .. } => {
                    for (edge, (target, args)) in term.edges().enumerate() {
                        if summary && edge == 0 {
                            continue;
                        }
                        if visited[target] {
                            return Err("unsupported loop".into());
                        }
                        self.charge(1 + frame.path.locals.len() + args.len())?;
                        let mut next = frame.path.clone();
                        next.args = frame.args(args)?;
                        if let Terminator::Branch { condition, .. } = term {
                            if !summary {
                                let test = if edge == 0 { "distinct" } else { "=" };
                                next.reach = self.define(
                                    "Bool",
                                    format!(
                                        "(and {} ({test} {} {ZERO}))",
                                        next.reach,
                                        frame.value(*condition)?
                                    ),
                                );
                            }
                        }
                        match &mut incoming[target] {
                            Some(old) => self.merge(old, next),
                            slot => *slot = Some(next),
                        }
                    }
                }
            }
        }
        Ok(frame.result)
    }

    fn instruction(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        frame: &mut Frame,
        inst: &MirInst,
        depth: usize,
    ) -> Result<()> {
        self.charge(1)?;
        if let MirInst::LocalSet { local, value } = *inst {
            frame.path.locals[local] = Some(frame.value(value)?.into());
            return Ok(());
        }
        let dst = inst.destination().ok_or("unsupported side effect")?;
        if !matches!(f.values[dst], Type::I64 | Type::Bool | Type::Unit) {
            return Err("unsupported value type".into());
        }
        let term = match *inst {
            MirInst::Const { value, .. } => literal(value),
            MirInst::LocalGet { local, .. } => frame.local(local)?.into(),
            MirInst::Unary { op, value, .. } => {
                let v = frame.value(value)?;
                self.word(match op {
                    UnaryOp::Neg => format!("(bvneg {v})"),
                    UnaryOp::Not => format!("(ite (= {v} {ZERO}) {ONE} {ZERO})"),
                    _ => return Err("unsupported conversion".into()),
                })
            }
            MirInst::Binary {
                op, left, right, ..
            } => {
                let a = frame.value(left)?;
                let b = frame.value(right)?;
                let result = self.word(binary(op, a, b)?);
                if matches!(op, BinOp::Div | BinOp::Rem) {
                    let trap = format!(
                        "(ite (= {b} {ZERO}) {ONE} (ite (and (= {a} {}) (= {b} {})) {TWO} {ZERO}))",
                        literal(i64::MIN),
                        literal(-1)
                    );
                    frame.trap(self, &trap);
                }
                result
            }
            MirInst::Arg { index, .. } => {
                let i = as_literal(frame.value(index)?)
                    .filter(|&i| i >= 0)
                    .ok_or("unsupported argument index")?;
                let name = format!("arg{i}");
                self.input(&name);
                name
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
                frame.trap(self, &out.trap);
                out.value
            }
            _ => return Err("unsupported instruction".into()),
        };
        frame.values[dst] = Some(term);
        Ok(())
    }

    fn counted_loop(
        &mut self,
        program: &MirProgram,
        f: &MirFunction,
        header: usize,
        preds: &[Vec<usize>],
        frame: &mut Frame,
        depth: usize,
    ) -> Result<bool> {
        let block = &f.blocks[header];
        let Some((index, guard)) = mir::loops::header(block) else {
            return Ok(false);
        };
        let body = &f.blocks[guard.body];
        if !matches!(body.terminator, Some(Terminator::Jump { target, .. }) if target == header)
            || preds[guard.body] != [header]
            || !body.params.is_empty()
            || !mir::loops::increments(body, index)
        {
            return Ok(false);
        }
        let bound = frame.value(guard.end)?.to_owned();
        let start = as_literal(frame.local(index)?).ok_or("unsupported loop start")?;
        let core = &body.instructions[..body.instructions.len() - 4];
        if core
            .iter()
            .any(|inst| matches!(inst, MirInst::LocalSet { local, .. } if *local == index))
        {
            return Err("loop counter reassigned".into());
        }
        if let Some(end) = as_literal(&bound).filter(|&end| end.saturating_sub(start) <= 64) {
            for i in start..end {
                frame.path.locals[index] = Some(literal(i));
                for inst in core {
                    self.instruction(program, f, frame, inst, depth)?;
                }
            }
            frame.path.locals[index] = Some(literal(start.max(end)));
            return Ok(true);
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
        if start != 0 || f.locals[acc] != Type::I64 {
            return Err("unsupported loop reduction".into());
        }
        let seed = frame.local(acc)?.to_owned();
        let mut step = |smt: &mut Self, i: &str, old: &str| -> Result<String> {
            frame.path.locals[index] = Some(i.into());
            frame.path.locals[acc] = Some(old.into());
            for inst in core {
                smt.instruction(program, f, frame, inst, depth)?;
            }
            Ok(frame.local(acc)?.into())
        };
        // Recover coefficients by evaluation, then prove the update for arbitrary i and acc.
        let offset = step(self, ZERO, ZERO)?;
        let second = step(self, ONE, ZERO)?;
        let slope = self.word(format!("(bvsub {second} {offset})"));
        let i = self.fresh_word();
        let old = self.fresh_word();
        let updated = step(self, &i, &old)?;
        self.lemmas.push(format!(
            "(distinct {updated} (bvadd {old} (bvadd (bvmul {slope} {i}) {offset})))"
        ));
        // Positive signed bounds prevent index wrap. Halve the even factor before multiplying.
        let n = bound;
        let parity = self.word(format!("(bvsrem {n} {TWO})"));
        let half = self.word(format!("(bvsdiv (bvsub {n} {parity}) {TWO})"));
        let triangle = self.word(format!("(bvmul {half} (bvadd (bvsub {n} {ONE}) {parity}))"));
        let result = self.word(format!(
            "(bvadd {seed} (bvadd (bvmul {slope} {triangle}) (bvmul {offset} {n})))"
        ));
        frame.path.locals[acc] =
            Some(self.word(format!("(ite (bvsle {n} {ZERO}) {seed} {result})")));
        frame.path.locals[index] = Some(self.word(format!("(ite (bvsle {n} {ZERO}) {ZERO} {n})")));
        for inst in core {
            if let Some(dst) = inst.destination() {
                frame.values[dst] = None;
            }
        }
        Ok(true)
    }

    fn fresh_word(&mut self) -> String {
        self.next += 1;
        let name = format!("t{}", self.next);
        writeln!(self.script, "(declare-const {name} {WORD})").unwrap();
        name
    }
}

fn binary(op: BinOp, a: &str, b: &str) -> Result<String> {
    use BinOp::*;
    let name = match op {
        Add => "bvadd",
        Sub => "bvsub",
        Mul => {
            if let Some(k) = as_literal(b)
                .map(|x| x as u64)
                .filter(|x| x.is_power_of_two())
            {
                return Ok(format!(
                    "(bvshl {a} {})",
                    literal(i64::from(k.trailing_zeros()))
                ));
            }
            "bvmul"
        }
        Div => "bvsdiv",
        Rem => "bvsrem",
        BitAnd => "bvand",
        BitOr => "bvor",
        BitXor => "bvxor",
        Eq => "=",
        Ne => "distinct",
        Lt => "bvslt",
        Le => "bvsle",
        Gt => "bvsgt",
        Ge => "bvsge",
        And | Or => return Err("logical operation without short-circuit CFG".into()),
    };
    let term = format!("({name} {a} {b})");
    Ok(if matches!(op, Eq | Ne | Lt | Le | Gt | Ge) {
        format!("(ite {term} {ONE} {ZERO})")
    } else {
        term
    })
}
