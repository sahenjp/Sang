use super::error::{Error, Result};
use super::syntax::{
    Assign, BinOp, Block, Expr, ExprKind, For, Function, IndexAssign, Let, MatchArm, Param,
    ParamType, Program, UnaryOp, VariantDef,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::fmt;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
/// A generic declaration whose layout is built once per concrete argument list.
#[derive(Clone, Debug)]
enum TemplateBody {
    Fields(Vec<Param>),
    Variants(Vec<VariantDef>),
}

#[derive(Clone, Debug)]
struct Template {
    generics: Vec<String>,
    body: TemplateBody,
}

/// Caps on monomorphization. Layouts bound the generated aggregate types and
/// instances bound the generated function bodies, so a generic that keeps
/// producing a fresh type argument fails instead of growing without end.
const MAX_LAYOUTS: usize = 1024;
const MAX_FUNCTION_INSTANCES: usize = 256;

/// Structs and enums are plain values. Only scalars and other plain values may be
/// embedded, so neither a borrowed slice nor an owned buffer can escape.
///
/// A generic declaration starts as a template. Each concrete argument list
/// appends one layout, so every later stage only ever sees ordinary layouts.
#[derive(Clone, Debug, Default)]
pub struct Structs {
    pub layouts: Vec<Layout>,
    ids: HashMap<String, Type>,
    templates: HashMap<String, Template>,
    instances: HashMap<(String, Vec<Type>), Type>,
    in_progress: Vec<(String, Vec<Type>)>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub name: String,
    pub fields: Vec<Field>,
    /// Nonempty for enums. The index is the tag in word zero.
    pub variants: Vec<Variant>,
    pub words: usize,
    /// The generic declaration this layout instantiates, if any.
    pub template: Option<String>,
    /// Concrete type arguments in declaration order.
    pub args: Vec<Type>,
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

fn template(generics: &[(String, Range<usize>)], body: TemplateBody) -> Result<Template> {
    let mut seen = HashSet::new();
    for (parameter, span) in generics {
        if !seen.insert(parameter.as_str()) {
            return Err(Error::at(
                format!("duplicate generic parameter {parameter}"),
                span.clone(),
            ));
        }
    }
    Ok(Template {
        generics: generics.iter().map(|(name, _)| name.clone()).collect(),
        body,
    })
}

/// Structural problems don't need any type resolution, so a generic declaration
/// reports them as soon as it is read rather than at its first instantiation.
fn validate_template(name: &str, body: &TemplateBody, span: &Range<usize>) -> Result<()> {
    match body {
        TemplateBody::Fields(fields) => {
            let mut seen = HashSet::new();
            for field in fields {
                if !seen.insert(field.name.as_str()) {
                    return Err(Error::at(
                        format!("duplicate field {}", field.name),
                        field.span.clone(),
                    ));
                }
                if matches!(field.ty, ParamType::SliceI64) {
                    return Err(Error::at(
                        "struct fields cannot contain borrowed slices",
                        field.ty_span.clone(),
                    ));
                }
            }
            Ok(())
        }
        TemplateBody::Variants(variants) => {
            if variants.is_empty() {
                return Err(Error::at(
                    "enum must have at least one variant",
                    span.clone(),
                ));
            }
            let mut seen = HashSet::new();
            for variant in variants {
                if !seen.insert(variant.name.as_str()) {
                    return Err(Error::at(
                        format!("duplicate variant {name}::{}", variant.name),
                        variant.span.clone(),
                    ));
                }
                for (ty, ty_span) in &variant.payload {
                    if matches!(ty, ParamType::SliceI64) {
                        return Err(Error::at(
                            "enum fields cannot contain borrowed slices",
                            ty_span.clone(),
                        ));
                    }
                }
            }
            Ok(())
        }
    }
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

    /// The declaration a type belongs to: the template name for an
    /// instantiation, the declaration name otherwise.
    fn base_name(&self, ty: Type) -> Option<&str> {
        match ty {
            Type::Struct(id) | Type::Enum(id) => self
                .layouts
                .get(id)
                .map(|layout| layout.template.as_deref().unwrap_or(&layout.name)),
            _ => None,
        }
    }

    /// Template name and concrete type arguments of an instantiation.
    fn origin(&self, ty: Type) -> Option<(&str, &[Type])> {
        let id = match ty {
            Type::Struct(id) | Type::Enum(id) => id,
            _ => return None,
        };
        let layout = self.layouts.get(id)?;
        layout
            .template
            .as_deref()
            .map(|name| (name, layout.args.as_slice()))
    }

    fn resolve(
        &mut self,
        ty: &ParamType,
        subst: &HashMap<String, Type>,
        span: Range<usize>,
    ) -> Result<Type> {
        match ty {
            ParamType::I64 => Ok(Type::I64),
            ParamType::SliceI64 => Ok(Type::Slice),
            ParamType::Named(name) if name == "bool" => Ok(Type::Bool),
            ParamType::Named(name) => {
                if let Some(ty) = subst.get(name) {
                    return Ok(*ty);
                }
                if let Some(&ty) = self.ids.get(name) {
                    return Ok(ty);
                }
                if self.templates.contains_key(name) {
                    return Err(Error::at(format!("type {name} needs type arguments"), span));
                }
                Err(Error::at(format!("unknown type {name}"), span))
            }
            ParamType::Apply(name, args) => {
                let mut resolved = Vec::with_capacity(args.len());
                for arg in args {
                    resolved.push(self.resolve(arg, subst, span.clone())?);
                }
                self.instantiate(name, &resolved, span)
            }
        }
    }

    fn application(&self, name: &str, args: &[Type]) -> String {
        let names: Vec<String> = args.iter().map(|ty| self.type_name(*ty)).collect();
        format!("{name}<{}>", names.join(", "))
    }

    /// Build the layout for one concrete argument list, memoized by arguments.
    fn instantiate(&mut self, name: &str, args: &[Type], span: Range<usize>) -> Result<Type> {
        let Some(template) = self.templates.get(name) else {
            return Err(Error::at(format!("type {name} is not generic"), span));
        };
        let generics = template.generics.clone();
        let body = template.body.clone();
        if generics.len() != args.len() {
            return Err(Error::at(
                format!(
                    "{name} expects {} type arguments, got {}",
                    generics.len(),
                    args.len()
                ),
                span,
            ));
        }
        let key = (name.to_owned(), args.to_vec());
        if let Some(&ty) = self.instances.get(&key) {
            return Ok(ty);
        }
        if self.in_progress.contains(&key) {
            return Err(Error::at(
                format!(
                    "recursive generic type involving {}",
                    self.application(name, args)
                ),
                span,
            ));
        }
        if self.layouts.len() >= MAX_LAYOUTS {
            return Err(Error::at("generic type instantiation limit exceeded", span));
        }
        self.in_progress.push(key.clone());
        let built = self.build(name, args, &generics, &body, &span);
        self.in_progress.pop();
        let ty = built?;
        self.instances.insert(key, ty);
        Ok(ty)
    }

    fn build(
        &mut self,
        name: &str,
        args: &[Type],
        generics: &[String],
        body: &TemplateBody,
        span: &Range<usize>,
    ) -> Result<Type> {
        let subst: HashMap<String, Type> =
            generics.iter().cloned().zip(args.iter().copied()).collect();
        let mut layout = Layout {
            name: self.application(name, args),
            fields: Vec::new(),
            variants: Vec::new(),
            words: 0,
            template: Some(name.to_owned()),
            args: args.to_vec(),
        };
        let is_enum = self.lay_out(&mut layout, body, &subst, span)?;
        let kind = if is_enum { "enum" } else { "struct" };
        if layout.words > 1024 {
            return Err(Error::at(
                format!("{kind} exceeds 1024 word limit"),
                span.clone(),
            ));
        }
        let id = self.layouts.len();
        self.layouts.push(layout);
        Ok(if is_enum {
            Type::Enum(id)
        } else {
            Type::Struct(id)
        })
    }

    /// Fill `layout`'s fields or variants, resolving member types through
    /// `subst`. Returns whether the declaration is an enum.
    fn lay_out(
        &mut self,
        layout: &mut Layout,
        body: &TemplateBody,
        subst: &HashMap<String, Type>,
        span: &Range<usize>,
    ) -> Result<bool> {
        match body {
            TemplateBody::Fields(fields) => {
                let mut seen = HashSet::new();
                let mut words = 0usize;
                for field in fields {
                    if !seen.insert(field.name.as_str()) {
                        return Err(Error::at(
                            format!("duplicate field {}", field.name),
                            field.span.clone(),
                        ));
                    }
                    let ty = self.member_type(&field.ty, subst, &field.ty_span, "struct")?;
                    layout.fields.push(Field {
                        name: field.name.clone(),
                        ty,
                        offset: words,
                    });
                    words += self.words(ty);
                }
                layout.words = words.max(1);
                Ok(false)
            }
            TemplateBody::Variants(variants) => {
                if variants.is_empty() {
                    return Err(Error::at(
                        "enum must have at least one variant",
                        span.clone(),
                    ));
                }
                let mut seen = HashSet::new();
                for variant in variants {
                    if !seen.insert(variant.name.as_str()) {
                        return Err(Error::at(
                            format!("duplicate variant {}::{}", layout.name, variant.name),
                            variant.span.clone(),
                        ));
                    }
                    let mut payload = Vec::new();
                    let mut words = 1usize;
                    for (ty, ty_span) in &variant.payload {
                        let ty = self.member_type(ty, subst, ty_span, "enum")?;
                        payload.push((words, ty));
                        words += self.words(ty);
                    }
                    layout.words = layout.words.max(words);
                    layout.variants.push(Variant {
                        name: variant.name.clone(),
                        payload,
                    });
                }
                Ok(true)
            }
        }
    }

    /// A non-generic declaration becomes an ordinary named layout.
    fn define(&mut self, name: &str, body: TemplateBody, span: &Range<usize>) -> Result<()> {
        let mut layout = Layout {
            name: name.to_owned(),
            fields: Vec::new(),
            variants: Vec::new(),
            words: 0,
            template: None,
            args: Vec::new(),
        };
        let is_enum = self.lay_out(&mut layout, &body, &HashMap::new(), span)?;
        let kind = if is_enum { "enum" } else { "struct" };
        if layout.words > 1024 {
            return Err(Error::at(
                format!("{kind} exceeds 1024 word limit"),
                span.clone(),
            ));
        }
        let id = self.layouts.len();
        self.layouts.push(layout);
        self.ids.insert(
            name.to_owned(),
            if is_enum {
                Type::Enum(id)
            } else {
                Type::Struct(id)
            },
        );
        Ok(())
    }

    fn field(&self, ty: Type, name: &str, span: Range<usize>) -> Result<Field> {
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
            .cloned()
            .ok_or_else(|| Error::at(format!("unknown field {name} on {}", layout.name), span))
    }

    /// The concrete type a variant path names, or `None` when a generic enum
    /// still needs its type arguments inferred from the payload.
    fn enum_type(
        &mut self,
        name: &str,
        type_args: &[ParamType],
        subst: &HashMap<String, Type>,
        span: Range<usize>,
    ) -> Result<Option<Type>> {
        if !type_args.is_empty() {
            let mut resolved = Vec::with_capacity(type_args.len());
            for arg in type_args {
                resolved.push(self.resolve(arg, subst, span.clone())?);
            }
            return self.instantiate(name, &resolved, span).map(Some);
        }
        match self.ids.get(name) {
            Some(&ty @ Type::Enum(_)) => Ok(Some(ty)),
            Some(_) => Err(Error::at(format!("unknown enum {name}"), span)),
            None => Ok(None),
        }
    }

    /// Generic parameters and variants of a generic enum template.
    fn generic_enum(&self, name: &str) -> Option<(Vec<String>, Vec<VariantDef>)> {
        let template = self.templates.get(name)?;
        let TemplateBody::Variants(variants) = &template.body else {
            return None;
        };
        Some((template.generics.clone(), variants.clone()))
    }

    fn variant_slot(
        layout: &Layout,
        variant: &str,
        arity: usize,
        span: &Range<usize>,
    ) -> Result<(usize, Vec<(usize, Type)>)> {
        let Some((tag, def)) = layout
            .variants
            .iter()
            .enumerate()
            .find(|(_, candidate)| candidate.name == variant)
        else {
            return Err(Error::at(
                format!("unknown variant {}::{variant}", layout.name),
                span.clone(),
            ));
        };
        if arity != def.payload.len() {
            return Err(Error::at(
                format!(
                    "{}::{variant} expects {} payload values, got {arity}",
                    layout.name,
                    def.payload.len()
                ),
                span.clone(),
            ));
        }
        Ok((tag, def.payload.clone()))
    }

    /// Resolve a `Name::Variant` match pattern against the concrete enum type
    /// being matched, so `Maybe<i64>` accepts a `Maybe::Some(x)` pattern.
    fn pattern_variant(
        &self,
        ty: Type,
        name: &str,
        variant: &str,
        arity: usize,
        span: Range<usize>,
    ) -> Result<(usize, Vec<(usize, Type)>)> {
        if self.base_name(ty) != Some(name) {
            return Err(Error::at(
                format!("match pattern expects {}, got {name}", self.type_name(ty)),
                span,
            ));
        }
        let Type::Enum(id) = ty else {
            return Err(Error::at(
                format!("match pattern expects an enum, got {}", self.type_name(ty)),
                span,
            ));
        };
        Self::variant_slot(&self.layouts[id], variant, arity, &span)
    }

    fn member_type(
        &mut self,
        ty: &ParamType,
        subst: &HashMap<String, Type>,
        span: &Range<usize>,
        kind: &str,
    ) -> Result<Type> {
        if matches!(ty, ParamType::SliceI64) {
            return Err(Error::at(
                format!("{kind} fields cannot contain borrowed slices"),
                span.clone(),
            ));
        }
        self.resolve(ty, subst, span.clone())
    }

    /// A member still waiting on a declaration that has no layout yet.
    fn mentions_unresolved(&self, ty: &ParamType, names: &HashSet<String>) -> bool {
        match ty {
            ParamType::Named(name) => names.contains(name.as_str()) && !self.ids.contains_key(name),
            ParamType::Apply(_, args) => {
                args.iter().any(|arg| self.mentions_unresolved(arg, names))
            }
            ParamType::I64 | ParamType::SliceI64 => false,
        }
    }

    fn collect(modules: &[&Program]) -> Result<Self> {
        let mut result = Self::default();
        let mut declared = HashSet::new();
        let mut names = HashSet::new();
        let mut pending: Vec<(String, Range<usize>, TemplateBody)> = Vec::new();
        for module in modules {
            for definition in &module.structs {
                if definition.name == "bool" {
                    return Err(Error::at(
                        "struct name bool is reserved",
                        definition.name_span.clone(),
                    ));
                }
                if !declared.insert(definition.name.clone()) {
                    return Err(Error::at(
                        format!("duplicate struct {}", definition.name),
                        definition.name_span.clone(),
                    ));
                }
                let body = TemplateBody::Fields(definition.fields.clone());
                if definition.generics.is_empty() {
                    names.insert(definition.name.clone());
                    pending.push((definition.name.clone(), definition.name_span.clone(), body));
                } else {
                    let declaration = template(&definition.generics, body)?;
                    validate_template(&definition.name, &declaration.body, &definition.name_span)?;
                    result
                        .templates
                        .insert(definition.name.clone(), declaration);
                }
            }
            for definition in &module.enums {
                if definition.name == "bool" {
                    return Err(Error::at(
                        "enum name bool is reserved",
                        definition.name_span.clone(),
                    ));
                }
                if !declared.insert(definition.name.clone()) {
                    return Err(Error::at(
                        format!("duplicate enum {}", definition.name),
                        definition.name_span.clone(),
                    ));
                }
                let body = TemplateBody::Variants(definition.variants.clone());
                if definition.generics.is_empty() {
                    names.insert(definition.name.clone());
                    pending.push((definition.name.clone(), definition.name_span.clone(), body));
                } else {
                    let declaration = template(&definition.generics, body)?;
                    validate_template(&definition.name, &declaration.body, &definition.name_span)?;
                    result
                        .templates
                        .insert(definition.name.clone(), declaration);
                }
            }
        }
        // Resolve both kinds together so nested by-value C types precede their uses.
        while !pending.is_empty() {
            let count = pending.len();
            let mut deferred = Vec::new();
            for (name, span, body) in pending {
                let wait = match &body {
                    TemplateBody::Fields(fields) => fields
                        .iter()
                        .any(|field| result.mentions_unresolved(&field.ty, &names)),
                    TemplateBody::Variants(variants) => variants.iter().any(|variant| {
                        variant
                            .payload
                            .iter()
                            .any(|(ty, _)| result.mentions_unresolved(ty, &names))
                    }),
                };
                if wait {
                    deferred.push((name, span, body));
                    continue;
                }
                result.define(&name, body, &span)?;
            }
            if deferred.len() == count {
                let (name, span, body) = &deferred[0];
                let kind = match body {
                    TemplateBody::Fields(_) => "struct",
                    TemplateBody::Variants(_) => "enum",
                };
                return Err(Error::at(
                    format!("recursive {kind} layout involving {name}"),
                    span.clone(),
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

#[derive(Clone, Debug)]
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

/// One pending monomorphized body. It is lowered after the function that
/// requested it finishes, so recursive instances never nest the lowerer.
struct PendingInstance {
    index: usize,
    subst: HashMap<String, Type>,
    name: String,
    signature: Signature,
}

/// State shared by every function body while generic calls are resolved.
struct Mono<'a> {
    structs: Structs,
    signatures: HashMap<String, Signature>,
    /// Generic function templates by name, with their declaration index.
    templates: HashMap<String, (usize, Vec<String>)>,
    decls: Vec<&'a Function>,
    functions: Vec<HirFunction>,
    pending: VecDeque<PendingInstance>,
    /// Requested instantiations, by declaration name and type arguments.
    instances: HashMap<(String, Vec<Type>), String>,
}

impl Mono<'_> {
    fn signature(&self, name: &str) -> Result<Signature> {
        self.signatures
            .get(name)
            .cloned()
            .ok_or_else(|| Error::new(format!("internal missing signature {name}")))
    }

    fn template(&self, name: &str) -> Option<(usize, Vec<String>)> {
        self.templates.get(name).cloned()
    }
}

/// A unique symbol per concrete type-argument list. Type arguments are already
/// reduced to layout ids, so the tag is stable inside one program.
fn type_tag(ty: Type) -> String {
    match ty {
        Type::I64 => "i64".to_owned(),
        Type::Bool => "bool".to_owned(),
        Type::CStr => "cstr".to_owned(),
        Type::Buffer => "buffer".to_owned(),
        Type::Slice => "slice".to_owned(),
        Type::Unit => "unit".to_owned(),
        Type::Struct(id) => format!("s{id}"),
        Type::Enum(id) => format!("e{id}"),
    }
}

/// `$` cannot appear in a Sang identifier, so an instance symbol never collides
/// with a declared function.
fn mangle(name: &str, type_args: &[Type]) -> String {
    let tags: Vec<String> = type_args.iter().map(|ty| type_tag(*ty)).collect();
    format!("{name}${}", tags.join("$"))
}

fn mentions_generic(ty: &ParamType, generics: &[String]) -> bool {
    match ty {
        ParamType::Named(name) => generics.iter().any(|generic| generic == name),
        ParamType::Apply(_, args) => args.iter().any(|arg| mentions_generic(arg, generics)),
        ParamType::I64 | ParamType::SliceI64 => false,
    }
}

struct Lowering<'a, 'm> {
    mono: &'m mut Mono<'a>,
    /// Type arguments of the instantiation being lowered, empty otherwise.
    subst: HashMap<String, Type>,
}

impl Lowering<'_, '_> {
    fn type_name(&self, ty: Type) -> String {
        self.mono.structs.type_name(ty)
    }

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
        &mut self,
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
        &mut self,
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
        &mut self,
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
            let field = self.mono.structs.field(expected, name, span.clone())?;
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
                    self.type_name(expected),
                    self.type_name(value.ty)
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
        &mut self,
        assign: &IndexAssign,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let target = self.lookup(scopes, &assign.name, assign.name_span.clone())?;
        if target.ty != Type::Buffer {
            return Err(Error::at(
                format!(
                    "indexed assignment expects an owned i64 buffer, got {}",
                    self.type_name(target.ty)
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
                format!("buffer index expects i64, got {}", self.type_name(index.ty)),
                index.span.clone(),
            ));
        }
        let value = self.lower_expr(&assign.value, scopes, id, false)?;
        if value.ty != Type::I64 {
            return Err(Error::at(
                format!(
                    "buffer element expects i64, got {}",
                    self.type_name(value.ty)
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
        &mut self,
        loop_stmt: &For,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let start = self.lower_expr(&loop_stmt.start, scopes, format!("{id}.start"), false)?;
        if start.ty != Type::I64 {
            return Err(Error::at(
                format!(
                    "for range start expects i64, got {}",
                    self.type_name(start.ty)
                ),
                start.span.clone(),
            ));
        }
        let end = self.lower_expr(&loop_stmt.end, scopes, format!("{id}.end"), false)?;
        if end.ty != Type::I64 {
            return Err(Error::at(
                format!("for range end expects i64, got {}", self.type_name(end.ty)),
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
        &mut self,
        expr: &Expr,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
        allow_buffer_alloc: bool,
    ) -> Result<HirExpr> {
        let span = expr.span.clone();
        let (ty, kind) = match &expr.kind {
            ExprKind::Variant(name, type_args, variant, args) => {
                self.lower_variant(name, type_args, variant, args, scopes, &id, span.clone())?
            }
            ExprKind::Match(value, arms) => {
                self.lower_match(value, arms, scopes, &id, span.clone())?
            }
            ExprKind::Struct(name, type_args, fields) => {
                self.lower_struct(name, type_args, fields, scopes, &id, span.clone())?
            }
            ExprKind::Field(base, name, field_span) => {
                let base = self.lower_expr(base, scopes, format!("{id}.base"), false)?;
                let field = self.mono.structs.field(base.ty, name, field_span.clone())?;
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
                            format!("unary - expects i64, got {}", self.type_name(got)),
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
                            self.type_name(left.ty),
                            self.type_name(right.ty)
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
                            self.type_name(left.ty)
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
            ExprKind::Call(name, type_args, args) => self.lower_call(
                name,
                type_args,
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
                            self.type_name(condition.ty)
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
                            self.type_name(then_ty),
                            self.type_name(else_ty)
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
                            self.type_name(base.ty)
                        ),
                        base.span.clone(),
                    ));
                }
                let index = self.lower_expr(index, scopes, format!("{id}.idx"), false)?;
                if index.ty != Type::I64 {
                    return Err(Error::at(
                        format!("buffer index expects i64, got {}", self.type_name(index.ty)),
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

    /// The concrete struct type a literal names, instantiating a generic
    /// declaration when the literal carries type arguments.
    fn literal_struct(
        &mut self,
        name: &str,
        type_args: &[ParamType],
        span: &Range<usize>,
    ) -> Result<Type> {
        if !type_args.is_empty() {
            let mut resolved = Vec::with_capacity(type_args.len());
            for arg in type_args {
                resolved.push(self.mono.structs.resolve(arg, &self.subst, span.clone())?);
            }
            let ty = self
                .mono
                .structs
                .instantiate(name, &resolved, span.clone())?;
            if !matches!(ty, Type::Struct(_)) {
                return Err(Error::at(format!("unknown struct {name}"), span.clone()));
            }
            return Ok(ty);
        }
        match self.mono.structs.ids.get(name) {
            Some(&ty @ Type::Struct(_)) => Ok(ty),
            Some(_) => Err(Error::at(format!("unknown struct {name}"), span.clone())),
            None if self.mono.structs.templates.contains_key(name) => Err(Error::at(
                format!("type {name} needs type arguments"),
                span.clone(),
            )),
            None => Err(Error::at(format!("unknown struct {name}"), span.clone())),
        }
    }

    fn lower_struct(
        &mut self,
        name: &str,
        type_args: &[ParamType],
        fields: &[super::syntax::FieldInit],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let ty = self.literal_struct(name, type_args, &span)?;
        let Type::Struct(index) = ty else {
            return Err(Error::at(format!("unknown struct {name}"), span));
        };
        let display = self.mono.structs.type_name(ty);
        let mut seen = HashSet::new();
        let mut values = Vec::new();
        for init in fields {
            let field = self.mono.structs.field(ty, &init.name, init.span.clone())?;
            if !seen.insert(field.offset) {
                return Err(Error::at(
                    format!("duplicate field {} on {display}", field.name),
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
                        "field {display}.{} expects {}, got {}",
                        field.name,
                        self.type_name(field.ty),
                        self.type_name(value.ty)
                    ),
                    value.span,
                ));
            }
            values.push((field.offset, value));
        }
        let declared: Vec<Field> = self.mono.structs.layouts[index].fields.clone();
        for field in &declared {
            if !seen.contains(&field.offset) {
                return Err(Error::at(
                    format!("missing field {} on {display}", field.name),
                    span,
                ));
            }
        }
        Ok((ty, HirExprKind::Struct(values)))
    }

    fn lower_variant(
        &mut self,
        name: &str,
        type_args: &[ParamType],
        variant: &str,
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let mut lowered = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            lowered.push(self.lower_expr(arg, scopes, format!("{id}.arg{index}"), false)?);
        }
        let declared = self
            .mono
            .structs
            .enum_type(name, type_args, &self.subst, span.clone())?;
        let ty = match declared {
            Some(ty) => ty,
            None => self.infer_enum(name, variant, &lowered, &span)?,
        };
        let Type::Enum(index) = ty else {
            return Err(Error::at(format!("unknown enum {name}"), span));
        };
        let display = self.mono.structs.type_name(ty);
        let (tag, payload) = Structs::variant_slot(
            &self.mono.structs.layouts[index],
            variant,
            args.len(),
            &span,
        )?;
        let mut fields = Vec::with_capacity(lowered.len());
        for (index, (value, &(offset, expected))) in lowered.iter().zip(&payload).enumerate() {
            if value.ty != expected {
                return Err(Error::at(
                    format!(
                        "{display}::{variant} argument {} expects {}, got {}",
                        index + 1,
                        self.type_name(expected),
                        self.type_name(value.ty)
                    ),
                    value.span.clone(),
                ));
            }
            fields.push((offset, value.clone()));
        }
        Ok((ty, HirExprKind::Variant(tag, fields)))
    }

    /// Infer an enum's type arguments from a variant payload, so
    /// `Maybe::Some(10)` picks `Maybe<i64>` without an explicit argument list.
    fn infer_enum(
        &mut self,
        name: &str,
        variant: &str,
        args: &[HirExpr],
        span: &Range<usize>,
    ) -> Result<Type> {
        let Some((generics, variants)) = self.mono.structs.generic_enum(name) else {
            return Err(Error::at(format!("unknown enum {name}"), span.clone()));
        };
        let Some(declared) = variants.iter().find(|candidate| candidate.name == variant) else {
            return Err(Error::at(
                format!("unknown variant {name}::{variant}"),
                span.clone(),
            ));
        };
        if args.len() != declared.payload.len() {
            return Err(Error::at(
                format!(
                    "{name}::{variant} expects {} payload values, got {}",
                    declared.payload.len(),
                    args.len()
                ),
                span.clone(),
            ));
        }
        let payload = declared.payload.clone();
        let mut bindings = HashMap::new();
        for ((ty, _), value) in payload.iter().zip(args) {
            self.unify(ty, value.ty, &generics, &mut bindings, &value.span)?;
        }
        let type_args = self.bindings_to_args(name, &generics, &bindings, span)?;
        self.mono
            .structs
            .instantiate(name, &type_args, span.clone())
    }

    /// Bind one declared parameter type to a concrete argument type. Declared
    /// types without generic parameters are left to the ordinary argument
    /// check so their diagnostics stay indexed.
    fn unify(
        &mut self,
        declared: &ParamType,
        actual: Type,
        generics: &[String],
        bindings: &mut HashMap<String, Type>,
        span: &Range<usize>,
    ) -> Result<()> {
        if !mentions_generic(declared, generics) {
            return Ok(());
        }
        match declared {
            ParamType::Named(name) => match bindings.get(name).copied() {
                Some(bound) if bound != actual => Err(Error::at(
                    format!(
                        "conflicting type arguments for {name}: {} and {}",
                        self.type_name(bound),
                        self.type_name(actual)
                    ),
                    span.clone(),
                )),
                Some(_) => Ok(()),
                None => {
                    bindings.insert(name.clone(), actual);
                    Ok(())
                }
            },
            ParamType::Apply(name, args) => {
                let Some((origin, concrete)) = self
                    .mono
                    .structs
                    .origin(actual)
                    .map(|(origin, args)| (origin.to_owned(), args.to_vec()))
                else {
                    return Err(Error::at(
                        format!("expects {name}, got {}", self.type_name(actual)),
                        span.clone(),
                    ));
                };
                if origin != *name || concrete.len() != args.len() {
                    return Err(Error::at(
                        format!("expects {name}, got {}", self.type_name(actual)),
                        span.clone(),
                    ));
                }
                for (declared, actual) in args.iter().zip(concrete) {
                    self.unify(declared, actual, generics, bindings, span)?;
                }
                Ok(())
            }
            ParamType::I64 | ParamType::SliceI64 => Ok(()),
        }
    }

    fn bindings_to_args(
        &self,
        name: &str,
        generics: &[String],
        bindings: &HashMap<String, Type>,
        span: &Range<usize>,
    ) -> Result<Vec<Type>> {
        let mut type_args = Vec::with_capacity(generics.len());
        for generic in generics {
            let Some(ty) = bindings.get(generic) else {
                return Err(Error::at(
                    format!("cannot infer type arguments for {name}: {generic} is unbound"),
                    span.clone(),
                ));
            };
            type_args.push(*ty);
        }
        Ok(type_args)
    }

    /// Request a monomorphized instance and return its symbol name. The
    /// signature is registered immediately so recursion into the same
    /// instantiation typechecks.
    fn instance(
        &mut self,
        name: &str,
        index: usize,
        type_args: &[Type],
        span: &Range<usize>,
    ) -> Result<String> {
        let key = (name.to_owned(), type_args.to_vec());
        if let Some(existing) = self.mono.instances.get(&key) {
            return Ok(existing.clone());
        }
        if self.mono.instances.len() >= MAX_FUNCTION_INSTANCES {
            return Err(Error::at(
                format!("generic instantiation limit exceeded for {name}"),
                span.clone(),
            ));
        }
        if type_args.contains(&Type::Buffer) {
            // An owned buffer is freed by the block that allocated it, so it
            // cannot cross a call boundary as a value. A `[i64]` parameter
            // still borrows one.
            return Err(Error::at(
                format!("cannot instantiate {name} with an owned i64 buffer"),
                span.clone(),
            ));
        }
        let Some((_, generics)) = self.mono.template(name) else {
            return Err(Error::new(format!("internal missing template {name}")));
        };
        let decl = self.mono.decls[index];
        let subst: HashMap<String, Type> = generics
            .iter()
            .cloned()
            .zip(type_args.iter().copied())
            .collect();
        let mut params = Vec::with_capacity(decl.params.len());
        for param in &decl.params {
            params.push(
                self.mono
                    .structs
                    .resolve(&param.ty, &subst, param.ty_span.clone())?,
            );
        }
        let result =
            self.mono
                .structs
                .resolve(&decl.return_type, &subst, decl.return_span.clone())?;
        if result == Type::Slice {
            return Err(Error::at(
                "cannot return a borrowed slice",
                decl.return_span.clone(),
            ));
        }
        let mangled = mangle(name, type_args);
        let signature = Signature { params, result };
        self.mono
            .signatures
            .insert(mangled.clone(), signature.clone());
        self.mono.instances.insert(key, mangled.clone());
        self.mono.pending.push_back(PendingInstance {
            index,
            subst,
            name: mangled.clone(),
            signature,
        });
        Ok(mangled)
    }

    fn lower_match(
        &mut self,
        value: &Expr,
        arms: &[MatchArm],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let value = self.lower_expr(value, scopes, format!("{id}.value"), false)?;
        let Type::Enum(index) = value.ty else {
            return Err(Error::at(
                format!("match expects an enum, got {}", self.type_name(value.ty)),
                value.span,
            ));
        };
        let layout_name = self.mono.structs.layouts[index].name.clone();
        let variant_names: Vec<String> = self.mono.structs.layouts[index]
            .variants
            .iter()
            .map(|variant| variant.name.clone())
            .collect();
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
                let (tag, payload) = self.mono.structs.pattern_variant(
                    value.ty,
                    name,
                    variant,
                    arm.bindings.len(),
                    arm.span.clone(),
                )?;
                if !seen.insert(tag) {
                    return Err(Error::at(
                        format!("duplicate match arm {name}::{variant}"),
                        arm.span.clone(),
                    ));
                }
                for ((binding, span), &(offset, ty)) in arm.bindings.iter().zip(&payload) {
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
                            self.type_name(expected),
                            self.type_name(ty)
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
            if let Some((_, missing)) = variant_names
                .iter()
                .enumerate()
                .find(|(tag, _)| !seen.contains(tag))
            {
                return Err(Error::at(
                    format!("non-exhaustive match: missing {layout_name}::{missing}"),
                    span,
                ));
            }
        }
        Ok((
            result.expect("exhaustive match on a nonempty enum"),
            HirExprKind::Match(Box::new(value), lowered),
        ))
    }

    fn lower_args(
        &mut self,
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
    ) -> Result<Vec<HirExpr>> {
        let mut lowered = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            lowered.push(self.lower_expr(arg, scopes, format!("{id}.arg{index}"), false)?);
        }
        Ok(lowered)
    }

    fn check_arguments(
        &self,
        name: &str,
        signature: &Signature,
        args: &[HirExpr],
        span: Range<usize>,
    ) -> Result<()> {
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
        for (index, (arg, expected)) in args.iter().zip(&signature.params).enumerate() {
            let compatible =
                arg.ty == *expected || (*expected == Type::Slice && arg.ty == Type::Buffer);
            if !compatible {
                return Err(Error::at(
                    format!(
                        "{name} argument {} expects {}, got {}",
                        index + 1,
                        self.type_name(*expected),
                        self.type_name(arg.ty)
                    ),
                    arg.span.clone(),
                ));
            }
        }
        Ok(())
    }

    fn lower_call(
        &mut self,
        name: &str,
        type_args: &[ParamType],
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
        span: Range<usize>,
        allow_buffer_alloc: bool,
    ) -> Result<(Type, HirExprKind)> {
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
                let lowered = self.lower_args(args, scopes, &id)?;
                for (label, arg) in ["length", "fill"].iter().zip(&lowered) {
                    if arg.ty != Type::I64 {
                        return Err(Error::at(
                            format!("buffer {label} expects i64, got {}", self.type_name(arg.ty)),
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
                let lowered = self.lower_args(args, scopes, &id)?;
                let value = lowered.into_iter().next().expect("length checked above");
                if !matches!(value.ty, Type::Buffer | Type::Slice) {
                    return Err(Error::at(
                        format!(
                            "len expects i64 buffer or [i64], got {}",
                            self.type_name(value.ty)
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
                let lowered = self.lower_args(args, scopes, &id)?;
                let value = lowered.into_iter().next().expect("length checked above");
                if value.ty != Type::I64 {
                    return Err(Error::at(
                        format!(
                            "{} expects i64, got {}",
                            if name == "arg" { "arg index" } else { name },
                            self.type_name(value.ty)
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
                if let Some((index, generics)) = self.mono.template(name) {
                    return self.lower_generic_call(
                        name, index, &generics, type_args, args, scopes, &id, span,
                    );
                }
                if !type_args.is_empty() {
                    return Err(Error::at(format!("function {name} is not generic"), span));
                }
                let Some(signature) = self.mono.signatures.get(name).cloned() else {
                    return Err(Error::at(format!("unknown function {name}"), span));
                };
                let lowered = self.lower_args(args, scopes, &id)?;
                self.check_arguments(name, &signature, &lowered, span)?;
                Ok((
                    signature.result,
                    HirExprKind::Call(name.to_owned(), lowered),
                ))
            }
        }
    }

    fn lower_generic_call(
        &mut self,
        name: &str,
        index: usize,
        generics: &[String],
        type_args: &[ParamType],
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let decl = self.mono.decls[index];
        if args.len() != decl.params.len() {
            return Err(Error::at(
                format!(
                    "{name} expects {} arguments, got {}",
                    decl.params.len(),
                    args.len()
                ),
                span,
            ));
        }
        let lowered = self.lower_args(args, scopes, id)?;
        let concrete = if !type_args.is_empty() {
            if type_args.len() != generics.len() {
                return Err(Error::at(
                    format!(
                        "{name} expects {} type arguments, got {}",
                        generics.len(),
                        type_args.len()
                    ),
                    span,
                ));
            }
            let mut resolved = Vec::with_capacity(type_args.len());
            for arg in type_args {
                resolved.push(self.mono.structs.resolve(arg, &self.subst, span.clone())?);
            }
            resolved
        } else {
            let mut bindings = HashMap::new();
            for (param, arg) in decl.params.iter().zip(&lowered) {
                self.unify(&param.ty, arg.ty, generics, &mut bindings, &arg.span)?;
            }
            self.bindings_to_args(name, generics, &bindings, &span)?
        };
        let mangled = self.instance(name, index, &concrete, &span)?;
        let signature = self.mono.signature(&mangled)?;
        self.check_arguments(name, &signature, &lowered, span)?;
        Ok((signature.result, HirExprKind::Call(mangled, lowered)))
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
    let mut structs = Structs::collect(modules)?;
    let decls: Vec<&Function> = modules
        .iter()
        .flat_map(|module| &module.functions)
        .collect();
    let mut signatures = HashMap::new();
    let mut externs = BTreeMap::new();
    let mut templates = HashMap::new();
    for (index, function) in decls.iter().enumerate() {
        if BUILTINS.contains(&function.name.as_str()) {
            return Err(Error::at(
                format!("function {} collides with a builtin", function.name),
                function.name_span.clone(),
            ));
        }
        if signatures.contains_key(&function.name) || templates.contains_key(&function.name) {
            return Err(Error::at(
                format!("duplicate function {}", function.name),
                function.name_span.clone(),
            ));
        }
        if !function.generics.is_empty() {
            if function.name == "main" {
                return Err(Error::at(
                    "main cannot be generic",
                    function.name_span.clone(),
                ));
            }
            if function.body.is_none() {
                return Err(Error::at(
                    "extern function cannot be generic",
                    function.name_span.clone(),
                ));
            }
            let mut generics = Vec::with_capacity(function.generics.len());
            let mut seen = HashSet::new();
            for (parameter, span) in &function.generics {
                if !seen.insert(parameter.as_str()) {
                    return Err(Error::at(
                        format!("duplicate generic parameter {parameter}"),
                        span.clone(),
                    ));
                }
                generics.push(parameter.clone());
            }
            templates.insert(function.name.clone(), (index, generics));
            continue;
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
        let result = structs.resolve(
            &function.return_type,
            &HashMap::new(),
            function.return_span.clone(),
        )?;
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
        let mut params = Vec::with_capacity(function.params.len());
        for param in &function.params {
            params.push(structs.resolve(&param.ty, &HashMap::new(), param.ty_span.clone())?);
        }
        signatures.insert(function.name.clone(), Signature { params, result });
    }
    let mut mono = Mono {
        structs,
        signatures,
        templates,
        decls,
        functions: Vec::new(),
        pending: VecDeque::new(),
        instances: HashMap::new(),
    };
    // Every plain function is checked, used or not. Generic bodies are checked
    // once per concrete instantiation, which is all that can execute.
    for index in 0..mono.decls.len() {
        let function = mono.decls[index];
        if !function.generics.is_empty() {
            continue;
        }
        // Extern declarations are checked for duplicate and builtin parameter
        // names here even though they produce no body.
        let signature = mono.signature(&function.name)?;
        let lowered = {
            let mut lowering = Lowering {
                mono: &mut mono,
                subst: HashMap::new(),
            };
            lower_function(function, &mut lowering, &signature, &function.name)?
        };
        if let Some(lowered) = lowered {
            mono.functions.push(lowered);
        }
    }
    while let Some(pending) = mono.pending.pop_front() {
        let PendingInstance {
            index,
            subst,
            name,
            signature,
        } = pending;
        let function = mono.decls[index];
        let lowered = {
            let mut lowering = Lowering {
                mono: &mut mono,
                subst,
            };
            lower_function(function, &mut lowering, &signature, &name)?
        }
        .ok_or_else(|| Error::new("internal generic instance without a body"))?;
        mono.functions.push(lowered);
    }
    if let Some(main) = mono.functions.iter().find(|f| f.name == "main") {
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
        writes_bytes: reachable_writes_bytes(&mono.functions),
        functions: mono.functions,
        externs,
        structs: mono.structs,
    })
}

fn lower_function(
    function: &Function,
    lowering: &mut Lowering<'_, '_>,
    signature: &Signature,
    name: &str,
) -> Result<Option<HirFunction>> {
    let mut scopes = vec![HashMap::new()];
    let mut params = Vec::new();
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
                lowering.type_name(signature.result),
                lowering.type_name(body_type)
            ),
            span,
        ));
    }
    Ok(Some(HirFunction {
        name: name.to_owned(),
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
