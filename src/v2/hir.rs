use super::error::{Error, Result};
use super::syntax::{
    Assign, BinOp, Block, Expr, ExprKind, For, Function, IndexAssign, Let, ParamType, Program,
    UnaryOp,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    I64,
    Bool,
    Buffer,
    Slice,
    Unit,
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::I64 => f.write_str("i64"),
            Type::Bool => f.write_str("bool"),
            Type::Buffer => f.write_str("i64 buffer"),
            Type::Slice => f.write_str("[i64]"),
            Type::Unit => f.write_str("unit"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HirProgram {
    /// Explicit byte output replaces the implicit printed main result, even for empty streams.
    pub writes_bytes: bool,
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
    pub statements: Vec<HirStmt>,
    pub tail: Option<HirExpr>,
}

#[derive(Clone, Debug)]
pub enum HirStmt {
    Let(HirLet),
    Assign(HirAssign),
    IndexAssign(HirIndexAssign),
    For(HirFor),
    While(HirExpr, HirBlock),
    Eval(HirExpr),
}

#[derive(Clone, Debug)]
pub struct HirLet {
    pub name: String,
    pub mutable: bool,
    pub value: HirExpr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirAssign {
    pub name: String,
    pub value: HirExpr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirIndexAssign {
    pub name: String,
    pub index: HirExpr,
    pub value: HirExpr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirFor {
    pub name: String,
    pub start: HirExpr,
    pub end: HirExpr,
    pub body: HirBlock,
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
    Index(Box<HirExpr>, Box<HirExpr>),
    Len(Box<HirExpr>),
    Buffer(Box<HirExpr>, Box<HirExpr>),
    Arg(Box<HirExpr>),
    ReadByte,
    WriteByte(Box<HirExpr>),
}

const BUILTINS: [&str; 5] = ["buffer", "len", "arg", "read_byte", "write_byte"];

struct Signature {
    params: Vec<Type>,
}

fn child_path(base: &str, segment: &str) -> String {
    if base.is_empty() {
        segment.to_owned()
    } else {
        format!("{base}.{segment}")
    }
}

#[derive(Clone, Copy)]
struct Binding {
    ty: Type,
    mutable: bool,
}

struct Lowering<'a> {
    writes_bytes: std::cell::Cell<bool>,
    signatures: &'a HashMap<String, Signature>,
}

impl Lowering<'_> {
    fn bind(
        &self,
        scopes: &mut Vec<HashMap<String, Binding>>,
        name: &str,
        ty: Type,
        mutable: bool,
        span: Range<usize>,
    ) -> Result<()> {
        if BUILTINS.contains(&name) {
            return Err(Error::at(
                format!("binding {name} collides with a builtin"),
                span,
            ));
        }
        if scopes.iter().any(|scope| scope.contains_key(name)) {
            return Err(Error::at(format!("duplicate binding {name}"), span));
        }
        scopes
            .last_mut()
            .ok_or_else(|| Error::new("internal missing scope"))?
            .insert(name.to_owned(), Binding { ty, mutable });
        Ok(())
    }

    fn lookup(
        &self,
        scopes: &[HashMap<String, Binding>],
        name: &str,
        span: Range<usize>,
    ) -> Result<Binding> {
        scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name))
            .copied()
            .ok_or_else(|| Error::at(format!("unknown variable {name}"), span))
    }

    fn lower_block(
        &self,
        block: &Block,
        scopes: &mut Vec<HashMap<String, Binding>>,
        base: &str,
    ) -> Result<(HirBlock, Type)> {
        scopes.push(HashMap::new());
        let result = (|| {
            let mut statements = Vec::new();
            let mut let_index = 0usize;
            let mut assign_index = 0usize;
            let mut set_index = 0usize;
            let mut while_index = 0usize;
            let mut for_index = 0usize;
            let mut eval_index = 0usize;
            for statement in &block.statements {
                let lowered = match statement {
                    super::syntax::Stmt::Let(binding) => {
                        let id = child_path(base, &format!("let{let_index}"));
                        let_index += 1;
                        self.lower_let(binding, scopes, id)?
                    }
                    super::syntax::Stmt::Assign(assign) => {
                        let id = child_path(base, &format!("assign{assign_index}"));
                        assign_index += 1;
                        self.lower_assign(assign, scopes, id)?
                    }
                    super::syntax::Stmt::IndexAssign(assign) => {
                        let id = child_path(base, &format!("set{set_index}"));
                        set_index += 1;
                        self.lower_index_assign(assign, scopes, id)?
                    }
                    super::syntax::Stmt::While {
                        condition, body, ..
                    } => {
                        let id = child_path(base, &format!("while{while_index}"));
                        while_index += 1;
                        let condition =
                            self.lower_expr(condition, scopes, format!("{id}.condition"), false)?;
                        if condition.ty != Type::Bool {
                            return Err(Error::at("while condition expects bool", condition.span));
                        }
                        let (body, _) = self.lower_block(body, scopes, &format!("{id}.body"))?;
                        HirStmt::While(condition, body)
                    }
                    super::syntax::Stmt::For(loop_stmt) => {
                        let id = child_path(base, &format!("for{for_index}"));
                        for_index += 1;
                        self.lower_for(loop_stmt, scopes, id)?
                    }
                    super::syntax::Stmt::Eval(eval) => {
                        let id = child_path(base, &format!("eval{eval_index}"));
                        eval_index += 1;
                        HirStmt::Eval(self.lower_expr(&eval.value, scopes, id, false)?)
                    }
                };
                statements.push(lowered);
            }
            let tail = block
                .tail
                .as_ref()
                .map(|tail| self.lower_expr(tail, scopes, child_path(base, "tail"), false))
                .transpose()?;
            let ty = tail.as_ref().map(|expr| expr.ty).unwrap_or(Type::Unit);
            Ok((HirBlock { statements, tail }, ty))
        })();
        scopes.pop();
        result
    }

    fn lower_let(
        &self,
        binding: &Let,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let value = self.lower_expr(&binding.value, scopes, id, true)?;
        if value.ty == Type::Unit {
            return Err(Error::at(
                format!("cannot bind unit expression to {}", binding.name),
                binding.value.span.clone(),
            ));
        }
        if value.ty == Type::Buffer && !matches!(value.kind, HirExprKind::Buffer(_, _)) {
            return Err(Error::at(
                format!("cannot copy or move buffer binding {}", binding.name),
                binding.value.span.clone(),
            ));
        }
        self.bind(
            scopes,
            &binding.name,
            value.ty,
            binding.mutable,
            binding.name_span.clone(),
        )?;
        Ok(HirStmt::Let(HirLet {
            name: binding.name.clone(),
            mutable: binding.mutable,
            value,
            span: binding.span.clone(),
        }))
    }

    fn lower_assign(
        &self,
        assign: &Assign,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let target = self.lookup(scopes, &assign.name, assign.name_span.clone())?;
        if !target.mutable {
            return Err(Error::at(
                format!("cannot assign immutable binding {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        if target.ty == Type::Buffer {
            return Err(Error::at(
                format!("cannot replace buffer binding {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        let value = self.lower_expr(&assign.value, scopes, id, false)?;
        if value.ty != target.ty {
            return Err(Error::at(
                format!(
                    "assignment to {} expects {}, got {}",
                    assign.name, target.ty, value.ty
                ),
                assign.value.span.clone(),
            ));
        }
        Ok(HirStmt::Assign(HirAssign {
            name: assign.name.clone(),
            value,
            span: assign.span.clone(),
        }))
    }

    fn lower_index_assign(
        &self,
        assign: &IndexAssign,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let target = self.lookup(scopes, &assign.name, assign.name_span.clone())?;
        if target.ty != Type::Buffer {
            return Err(Error::at(
                format!(
                    "indexed assignment expects an owned i64 buffer, got {}",
                    target.ty
                ),
                assign.name_span.clone(),
            ));
        }
        if !target.mutable {
            return Err(Error::at(
                format!("cannot write through immutable buffer {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        let index = self.lower_expr(&assign.index, scopes, format!("{id}.idx"), false)?;
        if index.ty != Type::I64 {
            return Err(Error::at(
                format!("buffer index expects i64, got {}", index.ty),
                index.span.clone(),
            ));
        }
        let value = self.lower_expr(&assign.value, scopes, id, false)?;
        if value.ty != Type::I64 {
            return Err(Error::at(
                format!("buffer element expects i64, got {}", value.ty),
                value.span.clone(),
            ));
        }
        Ok(HirStmt::IndexAssign(HirIndexAssign {
            name: assign.name.clone(),
            index,
            value,
            span: assign.span.clone(),
        }))
    }

    fn lower_for(
        &self,
        loop_stmt: &For,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let start = self.lower_expr(&loop_stmt.start, scopes, format!("{id}.start"), false)?;
        if start.ty != Type::I64 {
            return Err(Error::at(
                format!("for range start expects i64, got {}", start.ty),
                start.span.clone(),
            ));
        }
        let end = self.lower_expr(&loop_stmt.end, scopes, format!("{id}.end"), false)?;
        if end.ty != Type::I64 {
            return Err(Error::at(
                format!("for range end expects i64, got {}", end.ty),
                end.span.clone(),
            ));
        }
        scopes.push(HashMap::new());
        let body_result = (|| {
            self.bind(
                scopes,
                &loop_stmt.name,
                Type::I64,
                false,
                loop_stmt.name_span.clone(),
            )?;
            self.lower_block(&loop_stmt.body, scopes, &format!("{id}.body"))
        })();
        scopes.pop();
        let (body, _) = body_result?;
        Ok(HirStmt::For(HirFor {
            name: loop_stmt.name.clone(),
            start,
            end,
            body,
            span: loop_stmt.span.clone(),
        }))
    }

    fn lower_expr(
        &self,
        expr: &Expr,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
        allow_buffer_alloc: bool,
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
                let binding = self.lookup(scopes, name, span.clone())?;
                (binding.ty, HirExprKind::Var(name.clone()))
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
                let value = self.lower_expr(value, scopes, format!("{id}.x"), false)?;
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
                let left = self.lower_expr(left, scopes, format!("{id}.l"), false)?;
                let right = self.lower_expr(right, scopes, format!("{id}.r"), false)?;
                if left.ty != right.ty {
                    return Err(Error::at(
                        format!("operands differ: {} and {}", left.ty, right.ty),
                        span,
                    ));
                }
                if matches!(left.ty, Type::Buffer | Type::Slice | Type::Unit) {
                    return Err(Error::at(
                        format!("operator does not accept {} operands", left.ty),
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
            ExprKind::Call(name, args) => self.lower_call(
                name,
                args,
                scopes,
                id.clone(),
                span.clone(),
                allow_buffer_alloc,
            )?,
            ExprKind::If(condition, then_block, else_block) => {
                let condition = self.lower_expr(condition, scopes, format!("{id}.cond"), false)?;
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
                if matches!(then_ty, Type::Buffer | Type::Slice) {
                    return Err(Error::at(
                        format!("if branches cannot produce {then_ty}"),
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
            ExprKind::Index(base, index) => {
                let base = self.lower_expr(base, scopes, format!("{id}.base"), false)?;
                if !matches!(base.ty, Type::Buffer | Type::Slice) {
                    return Err(Error::at(
                        format!("indexing expects i64 buffer or [i64], got {}", base.ty),
                        base.span.clone(),
                    ));
                }
                let index = self.lower_expr(index, scopes, format!("{id}.idx"), false)?;
                if index.ty != Type::I64 {
                    return Err(Error::at(
                        format!("buffer index expects i64, got {}", index.ty),
                        index.span.clone(),
                    ));
                }
                (
                    Type::I64,
                    HirExprKind::Index(Box::new(base), Box::new(index)),
                )
            }
        };
        Ok(HirExpr { id, ty, kind, span })
    }

    fn lower_call(
        &self,
        name: &str,
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
        span: Range<usize>,
        allow_buffer_alloc: bool,
    ) -> Result<(Type, HirExprKind)> {
        let lower_args = |this: &Self,
                          scopes: &mut Vec<HashMap<String, Binding>>|
         -> Result<Vec<HirExpr>> {
            let mut lowered = Vec::new();
            for (index, arg) in args.iter().enumerate() {
                lowered.push(this.lower_expr(arg, scopes, format!("{id}.arg{index}"), false)?);
            }
            Ok(lowered)
        };
        match name {
            "buffer" => {
                if !allow_buffer_alloc {
                    return Err(Error::at(
                        "buffer allocation must initialize a let or mut binding directly",
                        span,
                    ));
                }
                if args.len() != 2 {
                    return Err(Error::at(
                        format!("buffer expects 2 arguments, got {}", args.len()),
                        span,
                    ));
                }
                let lowered = lower_args(self, scopes)?;
                for (label, arg) in ["length", "fill"].iter().zip(&lowered) {
                    if arg.ty != Type::I64 {
                        return Err(Error::at(
                            format!("buffer {label} expects i64, got {}", arg.ty),
                            arg.span.clone(),
                        ));
                    }
                }
                let mut lowered = lowered.into_iter();
                let len = lowered.next().expect("length checked above");
                let fill = lowered.next().expect("fill checked above");
                Ok((
                    Type::Buffer,
                    HirExprKind::Buffer(Box::new(len), Box::new(fill)),
                ))
            }
            "len" => {
                if args.len() != 1 {
                    return Err(Error::at(
                        format!("len expects 1 argument, got {}", args.len()),
                        span,
                    ));
                }
                let lowered = lower_args(self, scopes)?;
                let value = lowered.into_iter().next().expect("length checked above");
                if !matches!(value.ty, Type::Buffer | Type::Slice) {
                    return Err(Error::at(
                        format!("len expects i64 buffer or [i64], got {}", value.ty),
                        value.span.clone(),
                    ));
                }
                Ok((Type::I64, HirExprKind::Len(Box::new(value))))
            }
            "read_byte" => {
                if !args.is_empty() {
                    return Err(Error::at(
                        format!("read_byte expects 0 arguments, got {}", args.len()),
                        span,
                    ));
                }
                Ok((Type::I64, HirExprKind::ReadByte))
            }
            "arg" | "write_byte" => {
                if args.len() != 1 {
                    return Err(Error::at(
                        format!("{name} expects 1 argument, got {}", args.len()),
                        span,
                    ));
                }
                let lowered = lower_args(self, scopes)?;
                let value = lowered.into_iter().next().expect("length checked above");
                if value.ty != Type::I64 {
                    return Err(Error::at(
                        format!(
                            "{} expects i64, got {}",
                            if name == "arg" { "arg index" } else { name },
                            value.ty
                        ),
                        value.span.clone(),
                    ));
                }
                let kind = if name == "write_byte" {
                    self.writes_bytes.set(true);
                    HirExprKind::WriteByte(Box::new(value))
                } else {
                    HirExprKind::Arg(Box::new(value))
                };
                Ok((Type::I64, kind))
            }
            _ => {
                let signature = self
                    .signatures
                    .get(name)
                    .ok_or_else(|| Error::at(format!("unknown function {name}"), span.clone()))?;
                if args.len() != signature.params.len() {
                    return Err(Error::at(
                        format!(
                            "{name} expects {} arguments, got {}",
                            signature.params.len(),
                            args.len()
                        ),
                        span,
                    ));
                }
                let lowered = lower_args(self, scopes)?;
                for (index, (arg, expected)) in lowered.iter().zip(&signature.params).enumerate() {
                    let compatible =
                        arg.ty == *expected || (*expected == Type::Slice && arg.ty == Type::Buffer);
                    if !compatible {
                        return Err(Error::at(
                            format!(
                                "{name} argument {} expects {}, got {}",
                                index + 1,
                                expected,
                                arg.ty
                            ),
                            arg.span.clone(),
                        ));
                    }
                }
                Ok((Type::I64, HirExprKind::Call(name.to_owned(), lowered)))
            }
        }
    }
}

pub fn lower(program: &Program) -> Result<HirProgram> {
    let mut signatures = HashMap::new();
    let mut names = HashSet::new();
    for function in &program.functions {
        if BUILTINS.contains(&function.name.as_str()) {
            return Err(Error::at(
                format!("function {} collides with a builtin", function.name),
                function.name_span.clone(),
            ));
        }
        if !names.insert(function.name.as_str()) {
            return Err(Error::at(
                format!("duplicate function {}", function.name),
                function.name_span.clone(),
            ));
        }
        signatures.insert(
            function.name.clone(),
            Signature {
                params: function
                    .params
                    .iter()
                    .map(|param| match param.ty {
                        ParamType::I64 => Type::I64,
                        ParamType::SliceI64 => Type::Slice,
                    })
                    .collect(),
            },
        );
    }
    let lowering = Lowering {
        signatures: &signatures,
        writes_bytes: std::cell::Cell::new(false),
    };
    let mut functions = Vec::new();
    for function in &program.functions {
        functions.push(lower_function(function, &lowering)?);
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
    Ok(HirProgram {
        functions,
        writes_bytes: lowering.writes_bytes.get(),
    })
}

fn lower_function(function: &Function, lowering: &Lowering<'_>) -> Result<HirFunction> {
    let mut scopes = vec![HashMap::new()];
    let mut params = Vec::new();
    for param in &function.params {
        let ty = match param.ty {
            ParamType::I64 => Type::I64,
            ParamType::SliceI64 => Type::Slice,
        };
        lowering.bind(&mut scopes, &param.name, ty, false, param.span.clone())?;
        params.push((param.name.clone(), ty));
    }
    let (body, body_type) = lowering.lower_block(&function.body, &mut scopes, "")?;
    if body_type != Type::I64 {
        let span = function
            .body
            .tail
            .as_ref()
            .map(|tail| tail.span.clone())
            .unwrap_or(function.body.span.clone());
        return Err(Error::at(
            format!("{} returns i64, got {body_type}", function.name),
            span,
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
