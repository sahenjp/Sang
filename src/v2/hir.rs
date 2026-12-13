use super::error::{Error, Result};
use super::syntax::{BinOp, Block, Expr, ExprKind, Function, Program, UnaryOp};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    I64,
    Bool,
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::I64 => f.write_str("i64"),
            Type::Bool => f.write_str("bool"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HirProgram {
    pub functions: Vec<HirFunction>,
}

#[derive(Clone, Debug)]
pub struct HirFunction {
    pub name: String,
    pub params: Vec<(String, Type)>,
    pub return_type: Type,
    pub body: HirBlock,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirBlock {
    pub lets: Vec<HirLet>,
    pub tail: HirExpr,
}

#[derive(Clone, Debug)]
pub struct HirLet {
    pub name: String,
    pub value: HirExpr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirExpr {
    /// Deterministic function-local structural path, for example
    /// `tail.l` or `let0.cond`. Formatting and comments do not affect it.
    pub id: String,
    pub ty: Type,
    pub kind: HirExprKind,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub enum HirExprKind {
    Int(i64),
    Var(String),
    Unary(UnaryOp, Box<HirExpr>),
    Binary(BinOp, Box<HirExpr>, Box<HirExpr>),
    Call(String, Vec<HirExpr>),
    If(Box<HirExpr>, Box<HirBlock>, Box<HirBlock>),
}

struct Signature {
    arity: usize,
}

fn child_path(base: &str, segment: &str) -> String {
    if base.is_empty() {
        segment.to_owned()
    } else {
        format!("{base}.{segment}")
    }
}

struct Lowering<'a> {
    signatures: &'a HashMap<String, Signature>,
}

impl Lowering<'_> {
    fn bind(
        &self,
        scopes: &mut Vec<HashMap<String, Type>>,
        name: &str,
        ty: Type,
        span: Range<usize>,
    ) -> Result<()> {
        if scopes.iter().any(|scope| scope.contains_key(name)) {
            return Err(Error::at(format!("duplicate binding {name}"), span));
        }
        scopes
            .last_mut()
            .ok_or_else(|| Error::new("internal missing scope"))?
            .insert(name.to_owned(), ty);
        Ok(())
    }

    fn lower_block(
        &self,
        block: &Block,
        scopes: &mut Vec<HashMap<String, Type>>,
        base: &str,
    ) -> Result<(HirBlock, Type)> {
        scopes.push(HashMap::new());
        let result = (|| {
            let mut lets = Vec::new();
            for (index, binding) in block.lets.iter().enumerate() {
                let id = child_path(base, &format!("let{index}"));
                let value = self.lower_expr(&binding.value, scopes, id)?;
                self.bind(scopes, &binding.name, value.ty, binding.name_span.clone())?;
                lets.push(HirLet {
                    name: binding.name.clone(),
                    value,
                    span: binding.span.clone(),
                });
            }
            let tail_id = child_path(base, "tail");
            let tail = self.lower_expr(&block.tail, scopes, tail_id)?;
            let ty = tail.ty;
            Ok((HirBlock { lets, tail }, ty))
        })();
        scopes.pop();
        result
    }

    fn lower_expr(
        &self,
        expr: &Expr,
        scopes: &mut Vec<HashMap<String, Type>>,
        id: String,
    ) -> Result<HirExpr> {
        let span = expr.span.clone();
        let (ty, kind) = match &expr.kind {
            ExprKind::Int(text) => {
                let value = text
                    .parse::<i64>()
                    .map_err(|_| Error::at("integer literal out of range", span.clone()))?;
                (Type::I64, HirExprKind::Int(value))
            }
            ExprKind::Var(name) => {
                let ty = scopes
                    .iter()
                    .rev()
                    .find_map(|scope| scope.get(name))
                    .copied()
                    .ok_or_else(|| Error::at(format!("unknown variable {name}"), span.clone()))?;
                (ty, HirExprKind::Var(name.clone()))
            }
            ExprKind::Unary(op, value) => {
                if matches!(op, UnaryOp::Neg) {
                    if let ExprKind::Int(text) = &value.kind {
                        if text == "9223372036854775808" {
                            return Ok(HirExpr {
                                id,
                                ty: Type::I64,
                                kind: HirExprKind::Int(i64::MIN),
                                span,
                            });
                        }
                    }
                }
                let value = self.lower_expr(value, scopes, format!("{id}.x"))?;
                match (op, value.ty) {
                    (UnaryOp::Neg, Type::I64) => {
                        (Type::I64, HirExprKind::Unary(*op, Box::new(value)))
                    }
                    (UnaryOp::Neg, got) => {
                        return Err(Error::at(format!("unary - expects i64, got {got}"), span))
                    }
                }
            }
            ExprKind::Binary(op, left, right) => {
                let left = self.lower_expr(left, scopes, format!("{id}.l"))?;
                let right = self.lower_expr(right, scopes, format!("{id}.r"))?;
                if left.ty != right.ty {
                    return Err(Error::at(
                        format!("operands differ: {} and {}", left.ty, right.ty),
                        span,
                    ));
                }
                let ty = match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
                        if left.ty != Type::I64 {
                            return Err(Error::at("arithmetic expects i64 operands", span));
                        }
                        Type::I64
                    }
                    BinOp::Eq | BinOp::Ne => Type::Bool,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if left.ty != Type::I64 {
                            return Err(Error::at("ordered comparison expects i64 operands", span));
                        }
                        Type::Bool
                    }
                };
                (
                    ty,
                    HirExprKind::Binary(*op, Box::new(left), Box::new(right)),
                )
            }
            ExprKind::Call(name, args) => {
                let signature = self
                    .signatures
                    .get(name)
                    .ok_or_else(|| Error::at(format!("unknown function {name}"), span.clone()))?;
                if args.len() != signature.arity {
                    return Err(Error::at(
                        format!(
                            "{name} expects {} arguments, got {}",
                            signature.arity,
                            args.len()
                        ),
                        span,
                    ));
                }
                let mut lowered = Vec::new();
                for (index, arg) in args.iter().enumerate() {
                    let arg = self.lower_expr(arg, scopes, format!("{id}.arg{index}"))?;
                    if arg.ty != Type::I64 {
                        return Err(Error::at(
                            format!("{name} argument {} expects i64, got {}", index + 1, arg.ty),
                            arg.span.clone(),
                        ));
                    }
                    lowered.push(arg);
                }
                (Type::I64, HirExprKind::Call(name.clone(), lowered))
            }
            ExprKind::If(condition, then_block, else_block) => {
                let condition = self.lower_expr(condition, scopes, format!("{id}.cond"))?;
                if condition.ty != Type::Bool {
                    return Err(Error::at(
                        format!("if condition expects bool, got {}", condition.ty),
                        condition.span.clone(),
                    ));
                }
                let (then_block, then_ty) =
                    self.lower_block(then_block, scopes, &format!("{id}.then"))?;
                let (else_block, else_ty) =
                    self.lower_block(else_block, scopes, &format!("{id}.else"))?;
                if then_ty != else_ty {
                    return Err(Error::at(
                        format!("if branches differ: {then_ty} and {else_ty}"),
                        span,
                    ));
                }
                (
                    then_ty,
                    HirExprKind::If(
                        Box::new(condition),
                        Box::new(then_block),
                        Box::new(else_block),
                    ),
                )
            }
        };
        Ok(HirExpr { id, ty, kind, span })
    }
}

pub fn lower(program: &Program) -> Result<HirProgram> {
    let mut signatures = HashMap::new();
    let mut names = HashSet::new();
    for function in &program.functions {
        if !names.insert(function.name.as_str()) {
            return Err(Error::at(
                format!("duplicate function {}", function.name),
                function.name_span.clone(),
            ));
        }
        signatures.insert(
            function.name.clone(),
            Signature {
                arity: function.params.len(),
            },
        );
    }
    let mut functions = Vec::new();
    for function in &program.functions {
        functions.push(lower_function(function, &signatures)?);
    }
    if let Some(main) = functions.iter().find(|f| f.name == "main") {
        if !main.params.is_empty() {
            return Err(Error::at(
                "main must not have parameters",
                main.span.clone(),
            ));
        }
    } else {
        return Err(Error::new("missing fn main"));
    }
    Ok(HirProgram { functions })
}

fn lower_function(
    function: &Function,
    signatures: &HashMap<String, Signature>,
) -> Result<HirFunction> {
    let lowering = Lowering { signatures };
    let mut scopes = vec![HashMap::new()];
    let mut params = Vec::new();
    for param in &function.params {
        lowering.bind(&mut scopes, &param.name, Type::I64, param.span.clone())?;
        params.push((param.name.clone(), Type::I64));
    }
    let (body, body_type) = lowering.lower_block(&function.body, &mut scopes, "")?;
    if body_type != Type::I64 {
        return Err(Error::at(
            format!("{} returns i64, got {body_type}", function.name),
            function.body.tail.span.clone(),
        ));
    }
    Ok(HirFunction {
        name: function.name.clone(),
        params,
        return_type: Type::I64,
        body,
        span: function.span.clone(),
    })
}
