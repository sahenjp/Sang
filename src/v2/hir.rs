use super::error::{Error, Result};
use super::syntax::{
    Assign, BinOp, Block, Expr, ExprKind, For, Function, IndexAssign, Let, MatchArm, Param,
    ParamType, Program, UnaryOp, VariantDef,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::CString;
use std::fmt;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    Struct(usize),
    Enum(usize),
    I64,
    CStr,
    Bool,
    Buffer,
    Slice,
    Unit,
}

impl Type {
    pub fn is_aggregate(self) -> bool {
        matches!(self, Type::Struct(_) | Type::Enum(_))
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Enum(id) => write!(f, "enum #{id}"),
            Type::Struct(id) => write!(f, "struct #{id}"),
            Type::I64 => f.write_str("i64"),
            Type::CStr => f.write_str("cstr"),
            Type::Bool => f.write_str("bool"),
            Type::Buffer => f.write_str("i64 buffer"),
            Type::Slice => f.write_str("[i64]"),
            Type::Unit => f.write_str("unit"),
        }
    }
}

/// Structs and enums are plain values. Only scalars and other plain values may be
/// embedded, so neither a borrowed slice nor an owned buffer can escape.
#[derive(Clone, Debug, Default)]
pub struct Structs {
    pub layouts: Vec<Layout>,
    ids: HashMap<String, Type>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub name: String,
    pub fields: Vec<Field>,
    /// Nonempty for enums. The index is the tag in word zero.
    pub variants: Vec<Variant>,
    pub words: usize,
}

#[derive(Clone, Debug)]
pub struct Variant {
    pub name: String,
    pub payload: Vec<(usize, Type)>,
}

#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub ty: Type,
    /// Offset in 64-bit words, including all preceding nested fields.
    pub offset: usize,
}

impl Structs {
    pub fn words(&self, ty: Type) -> usize {
        match ty {
            Type::Struct(id) | Type::Enum(id) => self.layouts[id].words,
            _ => 1,
        }
    }

    pub fn type_name(&self, ty: Type) -> String {
        match ty {
            Type::Struct(id) | Type::Enum(id) => self.layouts[id].name.clone(),
            _ => ty.to_string(),
        }
    }

    fn resolve(&self, ty: &ParamType, span: Range<usize>) -> Result<Type> {
        match ty {
            ParamType::I64 => Ok(Type::I64),
            ParamType::SliceI64 => Ok(Type::Slice),
            ParamType::Named(name) if name == "bool" => Ok(Type::Bool),
            ParamType::Named(name) => self
                .ids
                .get(name)
                .copied()
                .ok_or_else(|| Error::at(format!("unknown type {name}"), span)),
        }
    }

    fn field(&self, ty: Type, name: &str, span: Range<usize>) -> Result<&Field> {
        let Type::Struct(id) = ty else {
            return Err(Error::at(
                format!("field access expects a struct, got {ty}"),
                span,
            ));
        };
        let layout = &self.layouts[id];
        layout
            .fields
            .iter()
            .find(|field| field.name == name)
            .ok_or_else(|| Error::at(format!("unknown field {name} on {}", layout.name), span))
    }

    fn variant(
        &self,
        name: &str,
        variant: &str,
        arity: usize,
        span: Range<usize>,
    ) -> Result<(Type, usize, &Variant)> {
        let Some(&ty @ Type::Enum(id)) = self.ids.get(name) else {
            return Err(Error::at(format!("unknown enum {name}"), span));
        };
        let Some((tag, def)) = self.layouts[id]
            .variants
            .iter()
            .enumerate()
            .find(|(_, v)| v.name == variant)
        else {
            return Err(Error::at(
                format!("unknown variant {name}::{variant}"),
                span,
            ));
        };
        if arity != def.payload.len() {
            return Err(Error::at(
                format!(
                    "{name}::{variant} expects {} payload values, got {arity}",
                    def.payload.len()
                ),
                span,
            ));
        }
        Ok((ty, tag, def))
    }

    fn member_type(&self, ty: &ParamType, span: &Range<usize>, kind: &str) -> Result<Type> {
        if matches!(ty, ParamType::SliceI64) {
            return Err(Error::at(
                format!("{kind} fields cannot contain borrowed slices"),
                span.clone(),
            ));
        }
        self.resolve(ty, span.clone())
    }

    fn collect(modules: &[&Program]) -> Result<Self> {
        enum Members<'a> {
            Fields(&'a [Param]),
            Variants(&'a [VariantDef]),
        }
        let mut pending: Vec<_> = modules
            .iter()
            .flat_map(|module| &module.structs)
            .map(|d| (&d.name, &d.name_span, Members::Fields(&d.fields)))
            .chain(
                modules
                    .iter()
                    .flat_map(|module| &module.enums)
                    .map(|d| (&d.name, &d.name_span, Members::Variants(&d.variants))),
            )
            .collect();
        let mut names = HashSet::new();
        for &(name, span, ref members) in &pending {
            let kind = match members {
                Members::Fields(_) => "struct",
                Members::Variants(_) => "enum",
            };
            if name == "bool" {
                return Err(Error::at(
                    format!("{kind} name bool is reserved"),
                    span.clone(),
                ));
            }
            if !names.insert(name) {
                return Err(Error::at(format!("duplicate {kind} {name}"), span.clone()));
            }
        }
        let mut result = Self::default();
        // Resolve both kinds together so nested by-value C types precede their uses.
        while !pending.is_empty() {
            let count = pending.len();
            let mut deferred = Vec::new();
            for (name, span, members) in pending {
                let unresolved = |ty: &ParamType| matches!(ty, ParamType::Named(n) if names.contains(n) && !result.ids.contains_key(n));
                let wait = match members {
                    Members::Fields(fields) => fields.iter().any(|f| unresolved(&f.ty)),
                    Members::Variants(variants) => variants
                        .iter()
                        .any(|v| v.payload.iter().any(|(ty, _)| unresolved(ty))),
                };
                if wait {
                    deferred.push((name, span, members));
                    continue;
                }
                let mut seen = HashSet::new();
                let mut layout = Layout {
                    name: name.clone(),
                    fields: Vec::new(),
                    variants: Vec::new(),
                    words: 0,
                };
                let id = result.layouts.len();
                let ty = match members {
                    Members::Fields(fields) => {
                        for field in fields {
                            if !seen.insert(&field.name) {
                                return Err(Error::at(
                                    format!("duplicate field {}", field.name),
                                    field.span.clone(),
                                ));
                            }
                            let ty = result.member_type(&field.ty, &field.ty_span, "struct")?;
                            layout.fields.push(Field {
                                name: field.name.clone(),
                                ty,
                                offset: layout.words,
                            });
                            layout.words += result.words(ty);
                        }
                        layout.words = layout.words.max(1);
                        Type::Struct(id)
                    }
                    Members::Variants(variants) => {
                        if variants.is_empty() {
                            return Err(Error::at(
                                "enum must have at least one variant",
                                span.clone(),
                            ));
                        }
                        for variant in variants {
                            if !seen.insert(&variant.name) {
                                return Err(Error::at(
                                    format!("duplicate variant {name}::{}", variant.name),
                                    variant.span.clone(),
                                ));
                            }
                            let mut payload = Vec::new();
                            let mut words = 1;
                            for (ty, ty_span) in &variant.payload {
                                let ty = result.member_type(ty, ty_span, "enum")?;
                                payload.push((words, ty));
                                words += result.words(ty);
                            }
                            layout.words = layout.words.max(words);
                            layout.variants.push(Variant {
                                name: variant.name.clone(),
                                payload,
                            });
                        }
                        Type::Enum(id)
                    }
                };
                if layout.words > 1024 {
                    let kind = if layout.variants.is_empty() {
                        "struct"
                    } else {
                        "enum"
                    };
                    return Err(Error::at(
                        format!("{kind} exceeds 1024 word limit"),
                        span.clone(),
                    ));
                }
                result.ids.insert(name.clone(), ty);
                result.layouts.push(layout);
            }
            if deferred.len() == count {
                let (name, span, members) = &deferred[0];
                let kind = match members {
                    Members::Fields(_) => "struct",
                    Members::Variants(_) => "enum",
                };
                return Err(Error::at(
                    format!("recursive {kind} layout involving {name}"),
                    (*span).clone(),
                ));
            }
            pending = deferred;
        }
        Ok(result)
    }
}

#[derive(Clone, Debug)]
pub struct HirProgram {
    pub structs: Structs,
    pub externs: BTreeMap<String, ExternSignature>,
    /// Byte output reachable from `main` replaces the implicit printed result,
    /// even for empty streams. Output only reachable from unused functions does
    /// not, so a library helper cannot change the program's own output.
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
    pub offsets: Vec<usize>,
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
pub struct HirMatchArm {
    pub tag: Option<usize>,
    pub bindings: Vec<(String, usize, Type)>,
    pub body: HirBlock,
}

#[derive(Clone, Debug)]
pub enum HirExprKind {
    Variant(usize, Vec<(usize, HirExpr)>),
    Match(Box<HirExpr>, Vec<HirMatchArm>),
    /// Keep initializer evaluation in source order, paired with layout offsets.
    Struct(Vec<(usize, HirExpr)>),
    Field(Box<HirExpr>, usize),
    Int(i64),
    Bool(bool),
    CStr(CString),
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

pub(crate) struct Signature {
    pub result: Type,
    pub params: Vec<Type>,
}

/// C integer widths apply only at the call boundary. Sang integers are i64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CType {
    I32,
    I64,
    CStr,
}

impl CType {
    fn parse(ty: &ParamType, span: Range<usize>) -> Result<Self> {
        match ty {
            ParamType::I64 => Ok(Self::I64),
            ParamType::Named(name) if name == "i32" => Ok(Self::I32),
            ParamType::Named(name) if name == "cstr" => Ok(Self::CStr),
            _ => Err(Error::at("extern C type must be i32, i64 or cstr", span)),
        }
    }

    fn sang_type(self) -> Type {
        match self {
            Self::I32 | Self::I64 => Type::I64,
            Self::CStr => Type::CStr,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExternSignature {
    pub params: Vec<CType>,
    pub result: CType,
}

impl ExternSignature {
    pub(crate) fn signature(&self) -> Signature {
        Signature {
            params: self.params.iter().map(|ty| ty.sang_type()).collect(),
            result: self.result.sang_type(),
        }
    }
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
    structs: &'a Structs,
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
        let mut expected = target.ty;
        let mut offsets = Vec::new();
        for (name, span) in &assign.fields {
            let field = self.structs.field(expected, name, span.clone())?;
            offsets.push(field.offset);
            expected = field.ty;
        }
        if target.ty == Type::Buffer {
            return Err(Error::at(
                format!("cannot replace buffer binding {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        let value = self.lower_expr(&assign.value, scopes, id, false)?;
        if value.ty != expected {
            let mut path = assign.name.clone();
            for (name, _) in &assign.fields {
                path.push('.');
                path.push_str(name);
            }
            return Err(Error::at(
                format!(
                    "assignment to {path} expects {}, got {}",
                    self.structs.type_name(expected),
                    self.structs.type_name(value.ty)
                ),
                assign.value.span.clone(),
            ));
        }
        Ok(HirStmt::Assign(HirAssign {
            offsets,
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
                    self.structs.type_name(target.ty)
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
                format!(
                    "buffer index expects i64, got {}",
                    self.structs.type_name(index.ty)
                ),
                index.span.clone(),
            ));
        }
        let value = self.lower_expr(&assign.value, scopes, id, false)?;
        if value.ty != Type::I64 {
            return Err(Error::at(
                format!(
                    "buffer element expects i64, got {}",
                    self.structs.type_name(value.ty)
                ),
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
                format!(
                    "for range start expects i64, got {}",
                    self.structs.type_name(start.ty)
                ),
                start.span.clone(),
            ));
        }
        let end = self.lower_expr(&loop_stmt.end, scopes, format!("{id}.end"), false)?;
        if end.ty != Type::I64 {
            return Err(Error::at(
                format!(
                    "for range end expects i64, got {}",
                    self.structs.type_name(end.ty)
                ),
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
            ExprKind::Variant(name, variant, args) => {
                let (ty, tag, def) =
                    self.structs
                        .variant(name, variant, args.len(), span.clone())?;
                let mut fields = Vec::new();
                for (i, (arg, &(offset, expected))) in args.iter().zip(&def.payload).enumerate() {
                    let value = self.lower_expr(arg, scopes, format!("{id}.arg{i}"), false)?;
                    if value.ty != expected {
                        return Err(Error::at(
                            format!(
                                "{name}::{variant} argument {} expects {}, got {}",
                                i + 1,
                                self.structs.type_name(expected),
                                self.structs.type_name(value.ty)
                            ),
                            value.span,
                        ));
                    }
                    fields.push((offset, value));
                }
                (ty, HirExprKind::Variant(tag, fields))
            }
            ExprKind::Match(value, arms) => {
                self.lower_match(value, arms, scopes, &id, span.clone())?
            }
            ExprKind::Struct(name, fields) => {
                let Some(&Type::Struct(index)) = self.structs.ids.get(name) else {
                    return Err(Error::at(format!("unknown struct {name}"), span));
                };
                let ty = Type::Struct(index);
                let mut seen = HashSet::new();
                let mut values = Vec::new();
                for init in fields {
                    let field = self.structs.field(ty, &init.name, init.span.clone())?;
                    if !seen.insert(field.offset) {
                        return Err(Error::at(
                            format!("duplicate field {} on {name}", field.name),
                            init.span.clone(),
                        ));
                    }
                    let value = self.lower_expr(
                        &init.value,
                        scopes,
                        format!("{id}.field_{}", field.name),
                        false,
                    )?;
                    if value.ty != field.ty {
                        return Err(Error::at(
                            format!(
                                "field {name}.{} expects {}, got {}",
                                field.name,
                                self.structs.type_name(field.ty),
                                self.structs.type_name(value.ty)
                            ),
                            value.span,
                        ));
                    }
                    values.push((field.offset, value));
                }
                for field in &self.structs.layouts[index].fields {
                    if !seen.contains(&field.offset) {
                        return Err(Error::at(
                            format!("missing field {} on {name}", field.name),
                            span,
                        ));
                    }
                }
                (ty, HirExprKind::Struct(values))
            }
            ExprKind::Field(base, name, field_span) => {
                let base = self.lower_expr(base, scopes, format!("{id}.base"), false)?;
                let field = self.structs.field(base.ty, name, field_span.clone())?;
                (field.ty, HirExprKind::Field(Box::new(base), field.offset))
            }
            ExprKind::CStr(text) => {
                let value = CString::new(text.as_bytes())
                    .map_err(|_| Error::at("cstr cannot contain NUL", span.clone()))?;
                (Type::CStr, HirExprKind::CStr(value))
            }
            ExprKind::Int(text) => {
                let value = text
                    .parse::<i64>()
                    .map_err(|_| Error::at("integer literal out of range", span.clone()))?;
                (Type::I64, HirExprKind::Int(value))
            }
            ExprKind::Bool(value) => (Type::Bool, HirExprKind::Bool(*value)),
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
                        return Err(Error::at(
                            format!("unary - expects i64, got {}", self.structs.type_name(got)),
                            span,
                        ))
                    }
                }
            }
            ExprKind::Binary(op, left, right) => {
                let left = self.lower_expr(left, scopes, format!("{id}.l"), false)?;
                let right = self.lower_expr(right, scopes, format!("{id}.r"), false)?;
                if left.ty != right.ty {
                    return Err(Error::at(
                        format!(
                            "operands differ: {} and {}",
                            self.structs.type_name(left.ty),
                            self.structs.type_name(right.ty)
                        ),
                        span,
                    ));
                }
                if matches!(
                    left.ty,
                    Type::Buffer
                        | Type::Slice
                        | Type::Unit
                        | Type::CStr
                        | Type::Struct(_)
                        | Type::Enum(_)
                ) {
                    return Err(Error::at(
                        format!(
                            "operator does not accept {} operands",
                            self.structs.type_name(left.ty)
                        ),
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
                        format!(
                            "if condition expects bool, got {}",
                            self.structs.type_name(condition.ty)
                        ),
                        condition.span.clone(),
                    ));
                }
                let (then_block, then_ty) =
                    self.lower_block(then_block, scopes, &format!("{id}.then"))?;
                let (else_block, else_ty) =
                    self.lower_block(else_block, scopes, &format!("{id}.else"))?;
                if then_ty != else_ty {
                    return Err(Error::at(
                        format!(
                            "if branches differ: {} and {}",
                            self.structs.type_name(then_ty),
                            self.structs.type_name(else_ty)
                        ),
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
                        format!(
                            "indexing expects i64 buffer or [i64], got {}",
                            self.structs.type_name(base.ty)
                        ),
                        base.span.clone(),
                    ));
                }
                let index = self.lower_expr(index, scopes, format!("{id}.idx"), false)?;
                if index.ty != Type::I64 {
                    return Err(Error::at(
                        format!(
                            "buffer index expects i64, got {}",
                            self.structs.type_name(index.ty)
                        ),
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

    fn lower_match(
        &self,
        value: &Expr,
        arms: &[MatchArm],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let value = self.lower_expr(value, scopes, format!("{id}.value"), false)?;
        let Type::Enum(index) = value.ty else {
            return Err(Error::at(
                format!(
                    "match expects an enum, got {}",
                    self.structs.type_name(value.ty)
                ),
                value.span,
            ));
        };
        let layout = &self.structs.layouts[index];
        let mut seen = HashSet::new();
        let mut wildcard = false;
        let mut result = None;
        let mut lowered = Vec::new();
        for (i, arm) in arms.iter().enumerate() {
            if wildcard {
                return Err(Error::at(
                    "unreachable match arm after wildcard",
                    arm.span.clone(),
                ));
            }
            let mut bindings = Vec::new();
            scopes.push(HashMap::new());
            let tag = if let Some((name, variant)) = &arm.pattern {
                let (ty, tag, def) =
                    self.structs
                        .variant(name, variant, arm.bindings.len(), arm.span.clone())?;
                if ty != value.ty {
                    return Err(Error::at(
                        format!("match pattern expects {}, got {name}", layout.name),
                        arm.span.clone(),
                    ));
                }
                if !seen.insert(tag) {
                    return Err(Error::at(
                        format!("duplicate match arm {name}::{variant}"),
                        arm.span.clone(),
                    ));
                }
                for ((binding, span), &(offset, ty)) in arm.bindings.iter().zip(&def.payload) {
                    if binding != "_" {
                        self.bind(scopes, binding, ty, false, span.clone())?;
                        bindings.push((binding.clone(), offset, ty));
                    }
                }
                Some(tag)
            } else {
                wildcard = true;
                None
            };
            let (body, ty) = self.lower_block(&arm.body, scopes, &format!("{id}.arm{i}"))?;
            scopes.pop();
            if matches!(ty, Type::Buffer | Type::Slice) {
                return Err(Error::at(
                    format!("match arms cannot produce {ty}"),
                    arm.body.span.clone(),
                ));
            }
            if let Some(expected) = result {
                if expected != ty {
                    return Err(Error::at(
                        format!(
                            "match arms differ: {} and {}",
                            self.structs.type_name(expected),
                            self.structs.type_name(ty)
                        ),
                        arm.body.span.clone(),
                    ));
                }
            }
            result = Some(ty);
            lowered.push(HirMatchArm {
                tag,
                bindings,
                body,
            });
        }
        if !wildcard {
            if let Some((_, missing)) = layout
                .variants
                .iter()
                .enumerate()
                .find(|(tag, _)| !seen.contains(tag))
            {
                return Err(Error::at(
                    format!(
                        "non-exhaustive match: missing {}::{}",
                        layout.name, missing.name
                    ),
                    span,
                ));
            }
        }
        Ok((
            result.expect("exhaustive match on a nonempty enum"),
            HirExprKind::Match(Box::new(value), lowered),
        ))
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
                            format!(
                                "buffer {label} expects i64, got {}",
                                self.structs.type_name(arg.ty)
                            ),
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
                        format!(
                            "len expects i64 buffer or [i64], got {}",
                            self.structs.type_name(value.ty)
                        ),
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
                            self.structs.type_name(value.ty)
                        ),
                        value.span.clone(),
                    ));
                }
                let kind = if name == "write_byte" {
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
                                self.structs.type_name(*expected),
                                self.structs.type_name(arg.ty)
                            ),
                            arg.span.clone(),
                        ));
                    }
                }
                Ok((
                    signature.result,
                    HirExprKind::Call(name.to_owned(), lowered),
                ))
            }
        }
    }
}

pub fn lower(program: &Program) -> Result<HirProgram> {
    if let Some(import) = program.imports.first() {
        return Err(Error::at(
            "imports require a source file path",
            import.span.clone(),
        ));
    }
    lower_modules(&[program])
}

pub(super) fn lower_modules(modules: &[&Program]) -> Result<HirProgram> {
    let structs = Structs::collect(modules)?;
    let declarations = || modules.iter().flat_map(|module| &module.functions);
    let mut signatures = HashMap::new();
    let mut externs = BTreeMap::new();
    for function in declarations() {
        if BUILTINS.contains(&function.name.as_str()) {
            return Err(Error::at(
                format!("function {} collides with a builtin", function.name),
                function.name_span.clone(),
            ));
        }
        if signatures.contains_key(&function.name) {
            return Err(Error::at(
                format!("duplicate function {}", function.name),
                function.name_span.clone(),
            ));
        }
        if function.body.is_none() {
            if function.name == "main" {
                return Err(Error::at(
                    "main cannot be extern",
                    function.name_span.clone(),
                ));
            }
            let params = function
                .params
                .iter()
                .map(|param| CType::parse(&param.ty, param.ty_span.clone()))
                .collect::<Result<Vec<_>>>()?;
            let result = CType::parse(&function.return_type, function.return_span.clone())?;
            if result == CType::CStr {
                return Err(Error::at(
                    "extern C result must be i32 or i64",
                    function.return_span.clone(),
                ));
            }
            let external = ExternSignature { params, result };
            signatures.insert(function.name.clone(), external.signature());
            externs.insert(function.name.clone(), external);
            continue;
        }
        let result = structs.resolve(&function.return_type, function.return_span.clone())?;
        if result == Type::Slice {
            return Err(Error::at(
                "cannot return a borrowed slice",
                function.return_span.clone(),
            ));
        }
        if function.name == "main" && result != Type::I64 {
            return Err(Error::at(
                "main must return i64",
                function.return_span.clone(),
            ));
        }
        let params = function
            .params
            .iter()
            .map(|param| structs.resolve(&param.ty, param.ty_span.clone()))
            .collect::<Result<Vec<_>>>()?;
        signatures.insert(function.name.clone(), Signature { params, result });
    }
    let lowering = Lowering {
        structs: &structs,
        signatures: &signatures,
    };
    let mut functions = Vec::new();
    for function in declarations() {
        if let Some(definition) = lower_function(function, &lowering)? {
            functions.push(definition);
        }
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
        writes_bytes: reachable_writes_bytes(&functions),
        functions,
        externs,
        structs,
    })
}

fn lower_function(function: &Function, lowering: &Lowering<'_>) -> Result<Option<HirFunction>> {
    let mut scopes = vec![HashMap::new()];
    let mut params = Vec::new();
    let signature = &lowering.signatures[&function.name];
    for (param, &ty) in function.params.iter().zip(&signature.params) {
        lowering.bind(&mut scopes, &param.name, ty, false, param.span.clone())?;
        params.push((param.name.clone(), ty));
    }
    let Some(block) = &function.body else {
        return Ok(None);
    };
    let (body, body_type) = lowering.lower_block(block, &mut scopes, "")?;
    if body_type != signature.result {
        let span = block
            .tail
            .as_ref()
            .map(|tail| tail.span.clone())
            .unwrap_or(block.span.clone());
        return Err(Error::at(
            format!(
                "{} returns {}, got {}",
                function.name,
                lowering.structs.type_name(signature.result),
                lowering.structs.type_name(body_type)
            ),
            span,
        ));
    }
    Ok(Some(HirFunction {
        name: function.name.clone(),
        params,
        return_type: signature.result,
        body,
        span: function.span.clone(),
    }))
}

/// What one function body does on its own, before any call edge is followed.
#[derive(Default)]
struct Effects {
    calls: HashSet<String>,
    writes_bytes: bool,
}

fn block_effects(block: &HirBlock, effects: &mut Effects) {
    for statement in &block.statements {
        match statement {
            HirStmt::Let(binding) => expr_effects(&binding.value, effects),
            HirStmt::Assign(assign) => expr_effects(&assign.value, effects),
            HirStmt::IndexAssign(assign) => {
                expr_effects(&assign.index, effects);
                expr_effects(&assign.value, effects);
            }
            HirStmt::While(condition, body) => {
                expr_effects(condition, effects);
                block_effects(body, effects);
            }
            HirStmt::For(loop_stmt) => {
                expr_effects(&loop_stmt.start, effects);
                expr_effects(&loop_stmt.end, effects);
                block_effects(&loop_stmt.body, effects);
            }
            HirStmt::Eval(value) => expr_effects(value, effects),
        }
    }
    if let Some(tail) = &block.tail {
        expr_effects(tail, effects);
    }
}

fn expr_effects(expr: &HirExpr, effects: &mut Effects) {
    match &expr.kind {
        HirExprKind::Call(name, args) => {
            effects.calls.insert(name.clone());
            for arg in args {
                expr_effects(arg, effects);
            }
        }
        HirExprKind::WriteByte(value) => {
            effects.writes_bytes = true;
            expr_effects(value, effects);
        }
        HirExprKind::Variant(_, values) | HirExprKind::Struct(values) => {
            for (_, value) in values {
                expr_effects(value, effects);
            }
        }
        HirExprKind::Match(value, arms) => {
            expr_effects(value, effects);
            for arm in arms {
                block_effects(&arm.body, effects);
            }
        }
        HirExprKind::Field(value, _)
        | HirExprKind::Unary(_, value)
        | HirExprKind::Len(value)
        | HirExprKind::Arg(value) => expr_effects(value, effects),
        HirExprKind::Binary(_, left, right)
        | HirExprKind::Index(left, right)
        | HirExprKind::Buffer(left, right) => {
            expr_effects(left, effects);
            expr_effects(right, effects);
        }
        HirExprKind::If(condition, then_block, else_block) => {
            expr_effects(condition, effects);
            block_effects(then_block, effects);
            block_effects(else_block, effects);
        }
        HirExprKind::Int(_)
        | HirExprKind::Bool(_)
        | HirExprKind::CStr(_)
        | HirExprKind::Var(_)
        | HirExprKind::ReadByte => {}
    }
}

fn function_effects(functions: &[HirFunction]) -> HashMap<&str, Effects> {
    functions
        .iter()
        .map(|function| {
            let mut effects = Effects::default();
            block_effects(&function.body, &mut effects);
            (function.name.as_str(), effects)
        })
        .collect()
}

/// Byte output only replaces the printed `main` result when `main` can reach it,
/// so a library helper nobody calls cannot silence the program's own output.
fn reachable_writes_bytes(functions: &[HirFunction]) -> bool {
    let effects = function_effects(functions);
    let mut pending = vec!["main"];
    let mut seen = HashSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name) {
            continue;
        }
        let Some(effect) = effects.get(name) else {
            continue;
        };
        if effect.writes_bytes {
            return true;
        }
        pending.extend(effect.calls.iter().map(String::as_str));
    }
    false
}

impl HirProgram {
    /// Extern symbols called from any function body. A declaration alone is not
    /// a use, and an unreachable caller still binds its symbol at link time.
    pub fn called_externs(&self) -> BTreeSet<&str> {
        let mut called = BTreeSet::new();
        for function in &self.functions {
            let mut effects = Effects::default();
            block_effects(&function.body, &mut effects);
            for call in &effects.calls {
                if let Some((name, _)) = self.externs.get_key_value(call.as_str()) {
                    called.insert(name.as_str());
                }
            }
        }
        called
    }
}
