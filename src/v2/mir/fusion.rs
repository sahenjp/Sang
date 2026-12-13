//! Forward the elements of freshly filled buffers into a pure reduction.
//! Keep the allocations, including their size and failure checks. Only the
//! stores and subsequent loads disappear. A producer that traps still evaluates
//! each element expression in the original order.

use crate::v2::hir::{
    HirExpr, HirExprKind as Expr, HirFunction, HirLet, HirProgram, HirStmt, Type,
};
use crate::v2::syntax::BinOp;
use std::collections::HashMap;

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
fn scalar(expr: &HirExpr) -> bool {
    match &expr.kind {
        Expr::Int(_) | Expr::Var(_) => expr.ty == Type::I64,
        Expr::Unary(_, x) => scalar(x),
        Expr::Binary(_, x, y) => scalar(x) && scalar(y),
        _ => false,
    }
}

struct FoldInputs<'a> {
    acc: &'a str,
    index: &'a str,
    producer_index: &'a str,
    elements: HashMap<&'a str, String>,
}

impl FoldInputs<'_> {
    // Only total operations may move before the next producer iteration.
    fn substitute(&self, expr: &mut HirExpr) -> Option<()> {
        let name = match &mut expr.kind {
            Expr::Int(_) => return Some(()),
            Expr::Var(name) if name == self.acc => ACC,
            Expr::Var(name) if name == self.index => self.producer_index,
            Expr::Index(base, index) if variable(index)? == self.index => {
                self.elements.get(variable(base)?)?
            }
            Expr::Unary(_, x) => return self.substitute(x),
            Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul, x, y) => {
                self.substitute(x)?;
                return self.substitute(y);
            }
            _ => return None,
        };
        expr.kind = Expr::Var(name.to_owned());
        Some(())
    }
}

pub(super) fn fuse(caller: &HirFunction, program: &HirProgram) -> Option<HirFunction> {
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
    if !matches!(producer.start.kind, Expr::Int(0))
        || !matches!(consumer.start.kind, Expr::Int(0))
        || !matches!(initial.value.kind, Expr::Int(_))
        || !update.offsets.is_empty()
        || update.name != initial.name
        || variable(callee.body.tail.as_ref()?)? != initial.name
        || producer.body.tail.is_some()
        || consumer.body.tail.is_some()
    {
        return None;
    }

    // The allocation suffix has no intervening calls, writes or aliases. Every
    // store is to the current index of a distinct buffer of exactly this length.
    let stores = &producer.body.statements;
    let allocations = prefix.get(prefix.len().checked_sub(stores.len())?..)?;
    let mut slots = HashMap::new();
    for statement in allocations {
        let HirStmt::Let(binding) = statement else {
            return None;
        };
        let Expr::Buffer(len, fill) = &binding.value.kind else {
            return None;
        };
        if !same_bound(len, &producer.end) || !matches!(fill.kind, Expr::Int(_)) {
            return None;
        }
        slots.insert(binding.name.as_str(), None);
    }
    let mut body = Vec::new();
    for (i, statement) in stores.iter().enumerate() {
        let HirStmt::IndexAssign(store) = statement else {
            return None;
        };
        let slot = slots.get_mut(store.name.as_str())?;
        if slot.is_some()
            || store.op.is_some()
            || variable(&store.index)? != producer.name
            || !scalar(&store.value)
        {
            return None;
        }
        let name = format!("$element{i}");
        *slot = Some(name.clone());
        body.push(HirStmt::Let(HirLet {
            name,
            mutable: false,
            value: store.value.clone(),
            span: store.span.clone(),
        }));
    }

    let mut inputs = FoldInputs {
        acc: &initial.name,
        index: &consumer.name,
        producer_index: &producer.name,
        elements: HashMap::new(),
    };
    for ((param, _), arg) in callee.params.iter().zip(args) {
        inputs
            .elements
            .insert(param, slots.get(variable(arg)?)?.clone()?);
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
