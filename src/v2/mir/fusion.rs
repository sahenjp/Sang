//! Forward the elements of freshly filled buffers into a pure reduction.
//! Keep the allocations, including their size and failure checks. Only the
//! stores and subsequent loads disappear. A producer that traps still evaluates
//! each element expression in the original order.

use crate::v2::hir::{
    HirExpr, HirExprKind as Expr, HirFor, HirFunction, HirLet, HirProgram, HirStmt, Type,
};
use crate::v2::syntax::{BinOp, Elem};
use std::collections::{HashMap, HashSet};

const ACC: &str = "$fold";

fn variable(expr: &HirExpr) -> Option<&str> {
    match &expr.kind {
        Expr::Var(name) => Some(name),
        _ => None,
    }
}

fn same_bound(a: &HirExpr, b: &HirExpr) -> bool {
    match (&a.kind, &b.kind) {
        (Expr::Int(a), Expr::Int(b)) => a == b,
        (Expr::Var(a), Expr::Var(b)) => a == b,
        _ => false,
    }
}

// A producer may use scalar arithmetic (including checked division), but it
// must neither observe the temporary buffers nor modify a captured loop bound.
fn scalar(expr: &HirExpr, modified: &HashSet<&str>) -> bool {
    match &expr.kind {
        Expr::Int(_) => true,
        Expr::Var(name) => expr.ty == Type::I64 && !modified.contains(name.as_str()),
        Expr::Unary(_, x) => scalar(x, modified),
        Expr::Binary(_, x, y) => scalar(x, modified) && scalar(y, modified),
        _ => false,
    }
}

struct FoldInputs<'a> {
    acc: Option<&'a str>,
    index: &'a str,
    producer_index: &'a str,
    elements: HashMap<&'a str, String>,
}

impl FoldInputs<'_> {
    // Only total operations may move before the next producer iteration.
    fn substitute(&self, expr: &mut HirExpr) -> Option<()> {
        let name = match &mut expr.kind {
            Expr::Int(_) => return Some(()),
            Expr::Var(name) if self.acc == Some(name.as_str()) => ACC,
            Expr::Var(name) if name == self.index => self.producer_index,
            Expr::Var(_) if self.acc.is_none() && expr.ty == Type::I64 => return Some(()),
            Expr::Index(base, index) if variable(index)? == self.index => {
                self.elements.get(variable(base)?)?
            }
            Expr::Unary(_, x) => return self.substitute(x),
            Expr::Binary(
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor,
                x,
                y,
            ) => {
                self.substitute(x)?;
                return self.substitute(y);
            }
            _ => return None,
        };
        expr.kind = Expr::Var(name.to_owned());
        Some(())
    }
}

struct Forwarded<'a> {
    elements: HashMap<&'a str, String>,
    body: Vec<HirStmt>,
}

// The allocation suffix has no calls, aliases or writes between allocation
// and the loop. Integer constants may initialize accumulators in that suffix.
fn forward<'a>(
    producer: &HirFor,
    prefix: &'a [HirStmt],
    modified: &HashSet<&str>,
) -> Option<Forwarded<'a>> {
    if producer.body.tail.is_some() || !matches!(producer.start.kind, Expr::Int(0)) {
        return None;
    }
    let stores = &producer.body.statements;
    let mut slots = HashSet::new();
    for statement in prefix.iter().rev() {
        if slots.len() == stores.len() {
            break;
        }
        let HirStmt::Let(binding) = statement else {
            return None;
        };
        match &binding.value.kind {
            Expr::Int(_) => continue,
            // Byte stores wrap to eight bits, which forwarding would skip.
            Expr::Buffer(len, fill)
                if binding.value.ty == Type::Buffer(Elem::I64)
                    && same_bound(len, &producer.end)
                    && matches!(fill.kind, Expr::Int(_)) =>
            {
                slots.insert(binding.name.as_str());
            }
            _ => return None,
        }
    }
    let mut elements = HashMap::new();
    let mut body = Vec::new();
    for (i, statement) in stores.iter().enumerate() {
        let HirStmt::IndexAssign(store) = statement else {
            return None;
        };
        let slot = slots.take(store.name.as_str())?;
        if store.op.is_some()
            || variable(&store.index)? != producer.name
            || !scalar(&store.value, modified)
        {
            return None;
        }
        let name = format!("$element{i}");
        elements.insert(slot, name.clone());
        body.push(HirStmt::Let(HirLet {
            name,
            mutable: false,
            value: store.value.clone(),
            span: store.span.clone(),
        }));
    }
    Some(Forwarded { elements, body })
}

// A local consumer may update several scalars in sequence (e.g. a prefix
// sum followed by a total). Never move a write across a producer that reads
// that scalar. Only literal initializers may move before the producer.
fn adjacent(caller: &HirFunction) -> Option<HirFunction> {
    let (HirStmt::For(consumer), before) = caller.body.statements.split_last()? else {
        return None;
    };
    if !matches!(consumer.start.kind, Expr::Int(0))
        || consumer.body.tail.is_some()
        || consumer.body.statements.is_empty()
        || !scalar(caller.body.tail.as_ref()?, &HashSet::new())
    {
        return None;
    }
    let at = before.iter().rposition(|s| matches!(s, HirStmt::For(_)))?;
    let HirStmt::For(producer) = &before[at] else {
        return None;
    };
    for init in &before[at + 1..] {
        let HirStmt::Let(binding) = init else {
            return None;
        };
        if !matches!(binding.value.kind, Expr::Int(_)) || binding.name == producer.name {
            return None;
        }
    }
    let mut modified = HashSet::new();
    for stmt in &consumer.body.statements {
        let HirStmt::Assign(update) = stmt else {
            return None;
        };
        if !update.offsets.is_empty() || update.value.ty != Type::I64 {
            return None;
        }
        modified.insert(update.name.as_str());
    }
    let Forwarded { elements, mut body } = forward(producer, &before[..at], &modified)?;
    match &consumer.end.kind {
        Expr::Len(buffer) if elements.contains_key(variable(buffer)?) => {}
        _ if same_bound(&producer.end, &consumer.end) => {}
        _ => return None,
    }
    let inputs = FoldInputs {
        acc: None,
        index: &consumer.name,
        producer_index: &producer.name,
        elements,
    };
    for stmt in &consumer.body.statements {
        let HirStmt::Assign(mut update) = stmt.clone() else {
            unreachable!()
        };
        inputs.substitute(&mut update.value)?;
        body.push(HirStmt::Assign(update));
    }
    let mut fused = caller.clone();
    let mut producer = producer.clone();
    producer.body.statements = body;
    fused.body.statements.remove(at);
    *fused.body.statements.last_mut()? = HirStmt::For(producer);
    Some(fused)
}

pub(super) fn fuse(caller: &HirFunction, program: &HirProgram) -> Option<HirFunction> {
    if !matches!(caller.body.tail.as_ref()?.kind, Expr::Call(..)) {
        return adjacent(caller);
    }
    let (HirStmt::For(producer), prefix) = caller.body.statements.split_last()? else {
        return None;
    };
    let Expr::Call(name, args) = &caller.body.tail.as_ref()?.kind else {
        return None;
    };
    let callee = program.functions.iter().find(|f| f.name == *name)?;
    let [HirStmt::Let(initial), HirStmt::For(consumer)] = callee.body.statements.as_slice() else {
        return None;
    };
    let [HirStmt::Assign(update)] = consumer.body.statements.as_slice() else {
        return None;
    };
    let Expr::Len(bound_buffer) = &consumer.end.kind else {
        return None;
    };
    if !matches!(consumer.start.kind, Expr::Int(0))
        || !matches!(initial.value.kind, Expr::Int(_))
        || !update.offsets.is_empty()
        || update.name != initial.name
        || variable(callee.body.tail.as_ref()?)? != initial.name
        || consumer.body.tail.is_some()
    {
        return None;
    }

    let Forwarded { elements, mut body } = forward(producer, prefix, &HashSet::new())?;
    let mut inputs = FoldInputs {
        acc: Some(&initial.name),
        index: &consumer.name,
        producer_index: &producer.name,
        elements: HashMap::new(),
    };
    for ((param, _), arg) in callee.params.iter().zip(args) {
        inputs
            .elements
            .insert(param, elements.get(variable(arg)?)?.clone());
    }
    inputs.elements.get(variable(bound_buffer)?)?;
    let mut update = update.clone();
    inputs.substitute(&mut update.value)?;
    update.name = ACC.to_owned();
    body.push(HirStmt::Assign(update));

    let mut fused = caller.clone();
    let mut initial = initial.clone();
    initial.name = ACC.to_owned();
    let mut producer = producer.clone();
    producer.body.statements = body;
    fused.body.statements.truncate(prefix.len());
    fused
        .body
        .statements
        .extend([HirStmt::Let(initial), HirStmt::For(producer)]);
    fused.body.tail.as_mut()?.kind = Expr::Var(ACC.to_owned());
    Some(fused)
}
