use super::error::{Error, Result};
use super::syntax::{
    Assign, BinOp, Block, Elem, Expr, ExprKind, For, Function, HandleArm, IndexAssign, Let, MatchArm,
    Param, ParamType, Program, Stmt, UnaryOp, VariantDef,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::fmt;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// Index into the program's interned function signatures.
    Fn(usize),
    Struct(usize),
    Enum(usize),
    I64,
    F64,
    CStr,
    Bool,
    Buffer(Elem),
    Slice(Elem),
    Unit,
}

impl Type {
    pub fn is_buffer(self) -> bool {
        matches!(self, Self::Buffer(_))
    }

    pub fn is_slice(self) -> bool {
        matches!(self, Self::Slice(_))
    }

    pub fn elem(self) -> Option<Elem> {
        match self {
            Self::Buffer(elem) | Self::Slice(elem) => Some(elem),
            _ => None,
        }
    }

    pub fn accepts(self, actual: Type) -> bool {
        self == actual || matches!((self, actual), (Self::Slice(a), Self::Buffer(b)) if a == b)
    }

    pub(super) fn unary_result(self, op: UnaryOp) -> Option<Type> {
        match (self, op) {
            (Type::Bool, UnaryOp::Not) => Some(Type::Bool),
            (Type::I64 | Type::F64, UnaryOp::Neg) => Some(self),
            (Type::I64, UnaryOp::ToF64) => Some(Type::F64),
            (Type::F64, UnaryOp::ToI64) => Some(Type::I64),
            _ => None,
        }
    }

    pub(super) fn binary_result(self, op: BinOp) -> Option<Type> {
        match op {
            BinOp::And | BinOp::Or => (self == Type::Bool).then_some(Type::Bool),
            BinOp::Eq | BinOp::Ne if self == Type::Bool => Some(Type::Bool),
            _ if !matches!(self, Type::I64 | Type::F64) => None,
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor if self == Type::I64 => Some(Type::I64),
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => None,
            BinOp::Rem if self == Type::F64 => None,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => Some(self),
            _ => Some(Type::Bool),
        }
    }

    pub fn is_aggregate(self) -> bool {
        matches!(self, Type::Struct(_) | Type::Enum(_))
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Fn(id) => write!(f, "fn #{id}"),
            Type::Enum(id) => write!(f, "enum #{id}"),
            Type::Struct(id) => write!(f, "struct #{id}"),
            Type::I64 => f.write_str("i64"),
            Type::F64 => f.write_str("f64"),
            Type::CStr => f.write_str("cstr"),
            Type::Bool => f.write_str("bool"),
            Type::Buffer(Elem::U8) => f.write_str("bytes"),
            Type::Buffer(Elem::I64) => f.write_str("i64 buffer"),
            Type::Slice(Elem::U8) => f.write_str("[u8]"),
            Type::Slice(Elem::I64) => f.write_str("[i64]"),
            Type::Unit => f.write_str("unit"),
        }
    }
}
/// Word layout of a handler frame. A `handle` block allocates one frame on its
/// own stack: the runtime links it into a global handler stack through word
/// zero, and every `perform` reads the tag and value words back.
pub const FRAME_PREV_WORD: usize = 0;
pub const FRAME_EFFECT_WORD: usize = 1;
pub const FRAME_SITE_WORD: usize = 2;
pub const FRAME_TAG_WORD: usize = 3;
pub const FRAME_VALUE_WORD: usize = 4;
pub const FRAME_CAPTURE_BASE: usize = 5;

/// Name of the hidden first parameter of a handler arm or dispatch function.
/// `$` cannot appear in a Sang identifier, so user code cannot name it.
pub const FRAME_PARAM: &str = "$frame";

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
    fn_types: Vec<Signature>,
    // Runtime calls use ordinary HIR/MIR calls, with concrete result layouts.
    pub(crate) runtime: BTreeMap<String, Signature>,
    builtin_result: bool,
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

struct TryShape {
    success_tag: usize,
    success_type: Type,
    failure_tag: usize,
    error_type: Option<Type>,
}

impl Structs {
    fn try_shape(&self, ty: Type) -> Option<TryShape> {
        let Type::Enum(index) = ty else { return None };
        let [first, second] = self.layouts[index].variants.as_slice() else {
            return None;
        };
        let (success, success_tag, failure, failure_tag) = match first.name.as_str() {
            "Ok" | "Some" => (first, 0, second, 1),
            _ => (second, 1, first, 0),
        };
        let &[(_, success_type)] = success.payload.as_slice() else {
            return None;
        };
        let error_type = match (
            success.name.as_str(),
            failure.name.as_str(),
            failure.payload.as_slice(),
        ) {
            ("Ok", "Err", &[(_, ty)]) => Some(ty),
            ("Some", "None", &[]) => None,
            _ => return None,
        };
        Some(TryShape {
            success_tag,
            success_type,
            failure_tag,
            error_type,
        })
    }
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
                if matches!(field.ty, ParamType::Slice(_)) {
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
                    if matches!(ty, ParamType::Slice(_)) {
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

    pub(super) fn function_type(&mut self, signature: Signature) -> Type {
        if let Some(index) = self.fn_types.iter().position(|sig| *sig == signature) {
            return Type::Fn(index);
        }
        self.fn_types.push(signature);
        Type::Fn(self.fn_types.len() - 1)
    }

    pub(super) fn function_signature(&self, ty: Type) -> Option<&Signature> {
        let Type::Fn(index) = ty else { return None };
        self.fn_types.get(index)
    }

    pub fn type_name(&self, ty: Type) -> String {
        match ty {
            Type::Fn(index) => {
                let sig = &self.fn_types[index];
                let params = sig
                    .params
                    .iter()
                    .map(|ty| self.type_name(*ty))
                    .collect::<Vec<_>>();
                format!("fn({}) {}", params.join(", "), self.type_name(sig.result))
            }
            Type::Struct(id) | Type::Enum(id) => self.layouts[id].name.clone(),
            Type::CStr => "str".to_owned(),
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
            ParamType::Fn(params, result) => {
                let params = params
                    .iter()
                    .map(|ty| self.resolve(ty, subst, span.clone()))
                    .collect::<Result<Vec<_>>>()?;
                let result = self.resolve(result, subst, span.clone())?;
                if result.is_slice() {
                    return Err(Error::at("cannot return a borrowed slice", span));
                }
                Ok(self.function_type(Signature { params, result }))
            }
            ParamType::I64 => Ok(Type::I64),
            ParamType::F64 => Ok(Type::F64),
            ParamType::Slice(elem) => Ok(Type::Slice(*elem)),
            ParamType::Named(name) if name == "str" => Ok(Type::CStr),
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
        let resolved = self.resolve(ty, subst, span.clone())?;
        if resolved.is_slice() {
            return Err(Error::at(
                format!("{kind} fields cannot contain borrowed slices"),
                span.clone(),
            ));
        }
        Ok(resolved)
    }

    /// A member still waiting on a declaration that has no layout yet.
    fn mentions_unresolved(&self, ty: &ParamType, names: &HashSet<String>) -> bool {
        match ty {
            ParamType::Fn(params, result) => params
                .iter()
                .chain([result.as_ref()])
                .any(|ty| self.mentions_unresolved(ty, names)),
            ParamType::Named(name) => names.contains(name.as_str()) && !self.ids.contains_key(name),
            ParamType::Apply(_, args) => {
                args.iter().any(|arg| self.mentions_unresolved(arg, names))
            }
            ParamType::I64 | ParamType::F64 | ParamType::Slice(_) => false,
        }
    }

    fn collect(modules: &[&Program]) -> Result<Self> {
        let mut result = Self::default();
        let mut declared = HashSet::new();
        let mut names = HashSet::new();
        let mut pending: Vec<(String, Range<usize>, TemplateBody)> = Vec::new();
        for module in modules {
            for definition in &module.structs {
                if matches!(definition.name.as_str(), "bool" | "str") {
                    return Err(Error::at(
                        format!("struct name {} is reserved", definition.name),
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
                if matches!(definition.name.as_str(), "bool" | "str") {
                    return Err(Error::at(
                        format!("enum name {} is reserved", definition.name),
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
        // Preserve programs defining their own Result. File primitives require
        // the standard tag order and one payload word for either variant.
        if !declared.contains("Result") {
            result.builtin_result = true;
            let variant = |name: &str, ty: &str| VariantDef {
                name: name.into(),
                span: 0..0,
                payload: vec![(ParamType::Named(ty.into()), 0..0)],
            };
            result.templates.insert(
                "Result".into(),
                Template {
                    generics: vec!["T".into(), "E".into()],
                    body: TemplateBody::Variants(vec![variant("Ok", "T"), variant("Err", "E")]),
                },
            );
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

/// One declared effect. Every operation carries and returns an `i64`.
#[derive(Clone, Debug)]
pub struct EffectInfo {
    pub name: String,
    pub ops: Vec<EffectOp>,
}

#[derive(Clone, Debug)]
pub struct EffectOp {
    pub name: String,
    pub params: Vec<Type>,
    /// Symbol of the generated `(frame, args...) -> i64` dispatch function,
    /// which selects the arm of the frame's handler site.
    pub dispatch: String,
}

#[derive(Clone, Debug)]
pub struct HirProgram {
    pub structs: Structs,
    pub effects: Vec<EffectInfo>,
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
    /// Whether this function can reach a `perform`, directly or through a
    /// callee. A handler abort unwinds through the return of every such
    /// function, so each call site checks the abort state afterwards.
    pub may_abort: bool,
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
    Break(Range<usize>),
    Continue(Range<usize>),
    While(HirExpr, HirBlock),
    Eval(HirExpr),
    /// Write one word of the enclosing handler frame.
    FrameStore {
        compound: bool,
        offset: usize,
        value: HirExpr,
    },
}

/// A `handle { body } with { ... }` expression. The arms live in generated
/// functions, so this node carries their symbols plus the frame slots that
/// connect them to the enclosing scope.
#[derive(Clone, Debug)]
pub struct HirHandle {
    pub effect: usize,
    pub site: usize,
    pub body: HirBlock,
    pub captures: Vec<HirCapture>,
    /// One arm symbol per declared operation, in declaration order.
    pub arms: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct HirCapture {
    pub name: String,
    pub ty: Type,
    pub offset: usize,
    pub mutable: bool,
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
    pub compound: bool,
    pub offsets: Vec<usize>,
    pub name: String,
    pub value: HirExpr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug)]
pub struct HirIndexAssign {
    pub name: String,
    pub index: HirExpr,
    /// `Some(op)` for `name[index] op= value`, lowered in MIR so the index is
    /// evaluated exactly once.
    pub op: Option<BinOp>,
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
    Try {
        value: Box<HirExpr>,
        success_tag: usize,
        failure_tag: usize,
        error_type: Option<Type>,
        return_tag: usize,
        return_type: Type,
    },
    /// Keep initializer evaluation in source order, paired with layout offsets.
    Struct(Vec<(usize, HirExpr)>),
    Field(Box<HirExpr>, usize),
    Int(i64),
    Float(f64),
    Bool(bool),
    CStr(CString),
    Var(String),
    Unary(UnaryOp, Box<HirExpr>),
    Binary(BinOp, Box<HirExpr>, Box<HirExpr>),
    FuncAddr(String),
    CallIndirect(Box<HirExpr>, Vec<HirExpr>),
    Call(String, Vec<HirExpr>),
    If(Box<HirExpr>, Box<HirBlock>, Box<HirBlock>),
    Index(Box<HirExpr>, Box<HirExpr>),
    BytesOf(Box<HirExpr>),
    Subslice(Box<HirExpr>, Box<HirExpr>, Box<HirExpr>),
    Len(Box<HirExpr>),
    Buffer(Box<HirExpr>, Box<HirExpr>),
    Arg(Box<HirExpr>),
    ReadByte,
    WriteByte(Box<HirExpr>),
    /// `perform Effect::op(args)`: the effect id, the operation index and the
    /// argument values.
    Perform(usize, usize, Vec<HirExpr>),
    Handle(Box<HirHandle>),
    /// Leave a handler arm: `abort` marks a plain value as the handler's
    /// result instead of a value returned to the perform site.
    Resume {
        abort: bool,
        value: Box<HirExpr>,
    },
    /// Read one word of the enclosing handler frame.
    FrameLoad(usize),
}

const LIBRARY: &[&str] = &[
    "push",
    "pop",
    "clear",
    "par_sum",
    "par_sum_by",
    "par_sum_with",
    "gpu_levenshtein_sum",
    "args_len",
    "arg_at",
    "print",
    "println",
    "eprintln",
    "exit",
    "str_count_byte",
    "str_len",
    "str_byte_at",
    "int_to_str",
    "parse_int",
    "str_eq",
    "str_starts_with",
    "str_ends_with",
    "str_find",
    "str_concat",
    "str_slice",
    "read_file",
    "read_line",
    "write_file",
    "inflate_raw",
];

/// Index of the buffer argument a builtin mutates in place, if any.
fn mutator_arg(name: &str) -> Option<usize> {
    match name {
        "push" | "pop" | "clear" | "push.u8" | "pop.u8" | "clear.u8" => Some(0),
        "inflate_raw" => Some(1),
        _ => None,
    }
}

pub(super) fn buffer_mutator(name: &str) -> bool {
    mutator_arg(name).is_some()
}

fn pure_i64_binary(name: &str) -> Option<BinOp> {
    match name {
        "bit_and" => Some(BinOp::BitAnd),
        "bit_or" => Some(BinOp::BitOr),
        "bit_xor" => Some(BinOp::BitXor),
        _ => None,
    }
}

fn builtin(name: &str) -> bool {
    pure_i64_binary(name).is_some()
        || matches!(name, "buffer" | "bytes" | "bytes_of" | "len" | "arg" | "read_byte" | "write_byte")
        || LIBRARY.contains(&name)
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// Frame slot when the binding is a handler-arm capture.
    capture: Option<usize>,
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
    effects: Vec<EffectInfo>,
    effect_ids: HashMap<String, usize>,
    /// Declared effects per function symbol, including generated arms.
    declared: HashMap<String, BTreeSet<usize>>,
    /// Arm symbols per effect, then per handle site, then per operation.
    handlers: Vec<Vec<Vec<String>>>,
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
        Type::F64 => "f64".to_owned(),
        Type::Bool => "bool".to_owned(),
        Type::CStr => "cstr".to_owned(),
        Type::Buffer(Elem::U8) => "bytes".to_owned(),
        Type::Buffer(Elem::I64) => "buffer".to_owned(),
        Type::Slice(Elem::U8) => "byteslice".to_owned(),
        Type::Slice(Elem::I64) => "slice".to_owned(),
        Type::Unit => "unit".to_owned(),
        Type::Fn(id) => format!("fn{id}"),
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
        ParamType::Fn(params, result) => params
            .iter()
            .chain([result.as_ref()])
            .any(|ty| mentions_generic(ty, generics)),
        ParamType::Named(name) => generics.iter().any(|generic| generic == name),
        ParamType::Apply(_, args) => args.iter().any(|arg| mentions_generic(arg, generics)),
        ParamType::I64 | ParamType::F64 | ParamType::Slice(_) => false,
    }
}

struct Lowering<'a, 'm> {
    mono: &'m mut Mono<'a>,
    return_type: Type,
    /// Type arguments of the instantiation being lowered, empty otherwise.
    subst: HashMap<String, Type>,
    /// Effects the enclosing declaration promises to perform.
    declared_effects: BTreeSet<usize>,
    /// Effects handled by the `handle` blocks that enclose the code being
    /// lowered, innermost last.
    handled: Vec<usize>,
    /// Effects whose handler arms are being lowered right now.
    arm_effects: Vec<usize>,
    loop_handler_depth: Option<usize>,
    /// Whether the enclosing declaration can reach a `perform`.
    enclosing_may_abort: bool,
    /// Outer locals are visible only for diagnostics, never as lambda bindings.
    outer_locals: HashSet<String>,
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
        if builtin(name) && name != "bytes" {
            return Err(Error::at(
                format!("binding {name} collides with a builtin"),
                span,
            ));
        }
        // A handler arm may shadow a captured outer binding with its own
        // parameter or local, so only real bindings collide.
        let shadowed = scopes
            .iter()
            .filter_map(|scope| scope.get(name))
            .any(|binding| binding.capture.is_none());
        if shadowed {
            return Err(Error::at(format!("duplicate binding {name}"), span));
        }
        scopes
            .last_mut()
            .ok_or_else(|| Error::new("internal missing scope"))?
            .insert(
                name.to_owned(),
                Binding {
                    ty,
                    mutable,
                    capture: None,
                },
            );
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
            .ok_or_else(|| {
                if self.outer_locals.contains(name) {
                    Error::at(format!("lambda cannot capture outer local {name}"), span)
                } else {
                    Error::at(format!("unknown variable {name}"), span)
                }
            })
    }

    fn lower_loop_body(
        &mut self,
        body: &Block,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
    ) -> Result<HirBlock> {
        let outer = self.loop_handler_depth.replace(self.handled.len());
        let result = self.lower_block(body, scopes, id);
        self.loop_handler_depth = outer;
        result.map(|(body, _)| body)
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
            for (index, statement) in block.statements.iter().enumerate() {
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
                        let body = self.lower_loop_body(body, scopes, &format!("{id}.body"))?;
                        HirStmt::While(condition, body)
                    }
                    super::syntax::Stmt::For(loop_stmt) => {
                        let id = child_path(base, &format!("for{for_index}"));
                        for_index += 1;
                        self.lower_for(loop_stmt, scopes, id)?
                    }
                    Stmt::Break(span) | Stmt::Continue(span) => {
                        let is_break = matches!(statement, Stmt::Break(_));
                        let keyword = if is_break { "break" } else { "continue" };
                        let invalid = if !self.arm_effects.is_empty() {
                            Some("is not allowed inside a handler arm")
                        } else if let Some(depth) = self.loop_handler_depth {
                            (depth != self.handled.len()).then_some("cannot cross a handle block")
                        } else {
                            Some("outside a loop")
                        };
                        if let Some(reason) = invalid {
                            return Err(Error::at(format!("{keyword} {reason}"), span.clone()));
                        }
                        if let Some(next) = block
                            .statements
                            .get(index + 1)
                            .map(Stmt::span)
                            .or_else(|| block.tail.as_ref().map(|e| e.span.clone()))
                        {
                            return Err(Error::at(
                                format!("unreachable code after {keyword}"),
                                next,
                            ));
                        }
                        if is_break {
                            HirStmt::Break(span.clone())
                        } else {
                            HirStmt::Continue(span.clone())
                        }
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
        if let Some((annotation, span)) = &binding.annotation {
            let expected = self
                .mono
                .structs
                .resolve(annotation, &self.subst, span.clone())?;
            if value.ty != expected {
                return Err(Error::at(
                    format!(
                        "binding {} expects {}, got {}",
                        binding.name,
                        self.type_name(expected),
                        self.type_name(value.ty)
                    ),
                    value.span.clone(),
                ));
            }
        }
        if value.ty == Type::Unit {
            return Err(Error::at(
                format!("cannot bind unit expression to {}", binding.name),
                binding.value.span.clone(),
            ));
        }
        if value.ty.is_buffer() && !matches!(value.kind, HirExprKind::Buffer(_, _)) {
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
        if let Some(offset) = target.capture {
            if !assign.fields.is_empty() {
                return Err(Error::at(
                    "a captured handler binding has no fields",
                    assign.name_span.clone(),
                ));
            }
            if !target.mutable {
                return Err(Error::at(
                    format!("cannot assign immutable binding {}", assign.name),
                    assign.name_span.clone(),
                ));
            }
            let value = self.lower_expr(
                &assign.value,
                scopes,
                if assign.op.is_some() {
                    format!("{id}.r")
                } else {
                    id.clone()
                },
                false,
            )?;
            if value.ty != Type::I64 {
                return Err(Error::at(
                    format!(
                        "assignment to {} expects i64, got {}",
                        assign.name,
                        self.type_name(value.ty)
                    ),
                    assign.value.span.clone(),
                ));
            }
            let value = match assign.op {
                Some(op) => self.compound_value(op, id, value, |lhs| HirExpr {
                    id: format!("{lhs}.l"),
                    ty: Type::I64,
                    kind: HirExprKind::FrameLoad(offset),
                    span: assign.name_span.clone(),
                }),
                None => value,
            };
            return Ok(HirStmt::FrameStore {
                compound: assign.op.is_some(),
                offset,
                value,
            });
        }
        if !target.mutable {
            return Err(Error::at(
                format!("cannot assign immutable binding {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        let mut expected = target.ty;
        let mut offsets = Vec::new();
        let mut field_tys = Vec::new();
        for (name, span) in &assign.fields {
            let field = self.mono.structs.field(expected, name, span.clone())?;
            offsets.push(field.offset);
            field_tys.push(field.ty);
            expected = field.ty;
        }
        if target.ty.is_buffer() {
            return Err(Error::at(
                format!("cannot replace buffer binding {}", assign.name),
                assign.name_span.clone(),
            ));
        }
        if assign
            .op
            .is_some_and(|op| expected.binary_result(op).is_none())
        {
            let mut path = assign.name.clone();
            for (name, _) in &assign.fields {
                path.push('.');
                path.push_str(name);
            }
            return Err(Error::at(
                format!(
                    "compound assignment to {path} expects i64, got {}",
                    self.type_name(expected)
                ),
                assign.name_span.clone(),
            ));
        }
        let value = self.lower_expr(
            &assign.value,
            scopes,
            if assign.op.is_some() {
                format!("{id}.r")
            } else {
                id.clone()
            },
            false,
        )?;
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
        let value = match assign.op {
            Some(op) => {
                let mut read = HirExpr {
                    id: format!("{id}.l"),
                    ty: target.ty,
                    kind: HirExprKind::Var(assign.name.clone()),
                    span: assign.name_span.clone(),
                };
                for (index, ((_, span), field_ty)) in
                    assign.fields.iter().zip(&field_tys).enumerate()
                {
                    read = HirExpr {
                        id: format!("{id}.l.{index}"),
                        ty: *field_ty,
                        kind: HirExprKind::Field(Box::new(read), offsets[index]),
                        span: span.clone(),
                    };
                }
                self.compound_value(op, id, value, |_| read)
            }
            None => value,
        };
        Ok(HirStmt::Assign(HirAssign {
            compound: assign.op.is_some(),
            offsets,
            name: assign.name.clone(),
            value,
            span: assign.span.clone(),
        }))
    }

    /// Wrap `lhs op value` around a compound assignment's operands, keeping the
    /// statement's own expression id on the resulting binary.
    fn compound_value(
        &self,
        op: BinOp,
        id: String,
        value: HirExpr,
        read: impl FnOnce(&str) -> HirExpr,
    ) -> HirExpr {
        let lhs = read(&id);
        let span = lhs.span.start..value.span.end;
        HirExpr {
            id,
            ty: value.ty,
            kind: HirExprKind::Binary(op, Box::new(lhs), Box::new(value)),
            span,
        }
    }

    fn lower_index_assign(
        &mut self,
        assign: &IndexAssign,
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
    ) -> Result<HirStmt> {
        let target = self.lookup(scopes, &assign.name, assign.name_span.clone())?;
        if !target.ty.is_buffer() {
            return Err(Error::at(
                format!(
                    "indexed assignment expects an owned buffer or bytes, got {}",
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
            op: assign.op,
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
            self.lower_loop_body(&loop_stmt.body, scopes, &format!("{id}.body"))
        })();
        scopes.pop();
        let body = body_result?;
        Ok(HirStmt::For(HirFor {
            name: loop_stmt.name.clone(),
            start,
            end,
            body,
            span: loop_stmt.span.clone(),
        }))
    }

    fn lower_lambda(
        &mut self,
        parameters: &[Param],
        annotation: Option<&ParamType>,
        block: &Block,
        outer: &[HashMap<String, Binding>],
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let mut scopes = vec![HashMap::new()];
        let mut params = Vec::new();
        for param in parameters {
            let ty = self
                .mono
                .structs
                .resolve(&param.ty, &self.subst, param.ty_span.clone())?;
            self.bind(&mut scopes, &param.name, ty, false, param.span.clone())?;
            params.push((param.name.clone(), ty));
        }
        let expected = annotation
            .map(|ty| self.mono.structs.resolve(ty, &self.subst, span.clone()))
            .transpose()?;
        // A lambda has its own return target and does not inherit handlers
        // from the expression that creates it.
        let mut outer_locals = self.outer_locals.clone();
        outer_locals.extend(outer.iter().flat_map(|scope| scope.keys().cloned()));
        let mut lowering = Lowering {
            mono: self.mono,
            return_type: expected.unwrap_or(Type::Unit),
            subst: self.subst.clone(),
            declared_effects: BTreeSet::new(),
            handled: Vec::new(),
            arm_effects: Vec::new(),
            loop_handler_depth: None,
            enclosing_may_abort: false,
            outer_locals,
        };
        let (body, result) = lowering.lower_block(block, &mut scopes, "")?;
        if let Some(expected) = expected {
            if result != expected {
                return Err(Error::at(
                    format!(
                        "lambda returns {}, got {}",
                        self.type_name(expected),
                        self.type_name(result)
                    ),
                    block.span.clone(),
                ));
            }
        }
        if matches!(result, Type::Unit | Type::Slice(_) | Type::Buffer(_)) {
            return Err(Error::at(
                format!("lambda cannot return {}", self.type_name(result)),
                block.span.clone(),
            ));
        }
        let name = format!("$lambda{}", self.mono.functions.len());
        let ty = self.mono.structs.function_type(Signature {
            params: params.iter().map(|(_, ty)| *ty).collect(),
            result,
        });
        self.mono.functions.push(HirFunction {
            name: name.clone(),
            params,
            return_type: result,
            body,
            span,
            may_abort: false,
        });
        Ok((ty, HirExprKind::FuncAddr(name)))
    }

    fn lower_name(
        &mut self,
        name: &str,
        scopes: &[HashMap<String, Binding>],
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        if scopes.iter().any(|scope| scope.contains_key(name)) || self.outer_locals.contains(name) {
            let binding = self.lookup(scopes, name, span)?;
            return Ok(match binding.capture {
                Some(offset) => (binding.ty, HirExprKind::FrameLoad(offset)),
                None => (binding.ty, HirExprKind::Var(name.to_owned())),
            });
        }
        let Some(decl) = self.mono.decls.iter().find(|f| f.name == name) else {
            return Err(Error::at(format!("unknown variable {name}"), span));
        };
        // Only ordinary Sang functions have the hidden fuel argument and
        // no effect obligations at an indirect call site.
        if decl.body.is_none() || !decl.effects.is_empty() || !decl.generics.is_empty() {
            let reason = if decl.body.is_none() {
                "extern functions use the C ABI"
            } else if !decl.effects.is_empty() {
                "function types cannot carry declared effects"
            } else {
                "generic functions require a concrete wrapper"
            };
            return Err(Error::at(
                format!("cannot use {name} as a function value: {reason}"),
                span,
            ));
        }
        let signature = self.mono.signature(name)?;
        Ok((
            self.mono.structs.function_type(signature),
            HirExprKind::FuncAddr(name.to_owned()),
        ))
    }

    fn indirect_call(
        &self,
        name: &str,
        callee: HirExpr,
        args: Vec<HirExpr>,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let Some(signature) = self.mono.structs.function_signature(callee.ty) else {
            return Err(Error::at(
                format!("{name} is not callable: got {}", self.type_name(callee.ty)),
                callee.span,
            ));
        };
        self.check_arguments(name, signature, &args, span)?;
        Ok((
            signature.result,
            HirExprKind::CallIndirect(Box::new(callee), args),
        ))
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
            ExprKind::Try(value) => {
                let value = self.lower_expr(value, scopes, format!("{id}.value"), false)?;
                self.lower_try(value, span.clone())?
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
            ExprKind::Float(text) => {
                let value = text
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| Error::at("float literal out of range", span.clone()))?;
                (Type::F64, HirExprKind::Float(value))
            }
            ExprKind::Bool(value) => (Type::Bool, HirExprKind::Bool(*value)),
            ExprKind::Var(name) => self.lower_name(name, scopes, span.clone())?,
            ExprKind::Lambda(params, result, body) => {
                self.lower_lambda(params, result.as_ref(), body, scopes, span.clone())?
            }
            ExprKind::Invoke(callee, args) => {
                let callee = self.lower_expr(callee, scopes, format!("{id}.callee"), false)?;
                let args = self.lower_args(args, scopes, &id)?;
                self.indirect_call("function value", callee, args, span.clone())?
            }
            ExprKind::Perform(effect, op, args) => {
                self.lower_perform(effect, op, args, scopes, &id, span.clone())?
            }
            ExprKind::Handle(body, arms) => {
                self.lower_handle(body, arms, scopes, &id, span.clone())?
            }
            ExprKind::Resume(value) => {
                let value = self.lower_expr(value, scopes, format!("{id}.x"), false)?;
                if value.ty != Type::I64 {
                    return Err(Error::at(
                        format!("resume expects i64, got {}", self.type_name(value.ty)),
                        value.span.clone(),
                    ));
                }
                (
                    Type::Unit,
                    HirExprKind::Resume {
                        abort: false,
                        value: Box::new(value),
                    },
                )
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
                let ty = value.ty.unary_result(*op).ok_or_else(|| {
                    let expected = match op {
                        UnaryOp::Not => "unary ! expects bool",
                        UnaryOp::Neg => "unary - expects i64 or f64",
                        UnaryOp::ToF64 => "as f64 expects i64",
                        UnaryOp::ToI64 => "as i64 expects f64",
                    };
                    Error::at(
                        format!("{expected}, got {}", self.type_name(value.ty)),
                        span.clone(),
                    )
                })?;
                (ty, HirExprKind::Unary(*op, Box::new(value)))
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
                let ty = left.ty.binary_result(*op).ok_or_else(|| {
                    let message = match (left.ty, op) {
                        (_, BinOp::And | BinOp::Or) => {
                            "logical operator expects bool operands".to_owned()
                        }
                        (Type::Bool, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge) => {
                            "ordered comparison expects i64 or f64 operands".to_owned()
                        }
                        (Type::Bool, _) => {
                            "arithmetic expects i64 operands or f64 operands".to_owned()
                        }
                        (Type::F64, BinOp::Rem) => "remainder expects i64 operands".to_owned(),
                        _ => format!(
                            "operator does not accept {} operands",
                            self.type_name(left.ty)
                        ),
                    };
                    Error::at(message, span.clone())
                })?;
                (
                    ty,
                    HirExprKind::Binary(*op, Box::new(left), Box::new(right)),
                )
            }
            ExprKind::Call(name, type_args, args, field) => self.lower_call(
                name,
                field.as_ref(),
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
                if matches!(then_ty, Type::Buffer(_) | Type::Slice(_)) {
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
            ExprKind::Subslice(base, start, end) => {
                let base = self.lower_expr(base, scopes, format!("{id}.base"), false)?;
                let elem = base.ty.elem().ok_or_else(|| Error::at("slicing expects a buffer or slice", base.span.clone()))?;
                let start = self.lower_expr(start, scopes, format!("{id}.start"), false)?;
                let end = self.lower_expr(end, scopes, format!("{id}.end"), false)?;
                for bound in [&start, &end] {
                    if bound.ty != Type::I64 {
                        return Err(Error::at("slice bound expects i64", bound.span.clone()));
                    }
                }
                (Type::Slice(elem), HirExprKind::Subslice(Box::new(base), Box::new(start), Box::new(end)))
            }
            ExprKind::Index(base, index) => {
                let base = self.lower_expr(base, scopes, format!("{id}.base"), false)?;
                if !matches!(base.ty, Type::Buffer(_) | Type::Slice(_)) {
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
            ParamType::Fn(params, result) => {
                let Some(sig) = self
                    .mono
                    .structs
                    .function_signature(actual)
                    .cloned()
                    .filter(|sig| sig.params.len() == params.len())
                else {
                    return Err(Error::at(
                        format!(
                            "expected function with {} parameters, got {}",
                            params.len(),
                            self.type_name(actual)
                        ),
                        span.clone(),
                    ));
                };
                for (declared, concrete) in params.iter().zip(sig.params) {
                    self.unify(declared, concrete, generics, bindings, span)?;
                }
                self.unify(result, sig.result, generics, bindings, span)
            }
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
            ParamType::I64 | ParamType::F64 | ParamType::Slice(_) => Ok(()),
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
        if type_args.iter().any(|ty| ty.is_buffer()) {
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
        if result.is_slice() {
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

    fn lower_try(&self, value: HirExpr, span: Range<usize>) -> Result<(Type, HirExprKind)> {
        let Some(input) = self.mono.structs.try_shape(value.ty) else {
            let actual = self.type_name(value.ty);
            return Err(Error::at(
                format!(
                    "operator ? expects a two-variant enum with Ok(T)/Err(E) or Some(T)/None, got {actual}"
                ),
                span,
            ));
        };
        // Handler arms lower to separate functions with a unit return type.
        if !self.arm_effects.is_empty() {
            return Err(Error::at(
                "operator ? cannot return from a handler arm",
                span,
            ));
        }
        let output = self.mono.structs.try_shape(self.return_type);
        let Some(output) = output.filter(|out| out.error_type == input.error_type) else {
            let required = match input.error_type {
                Some(ty) => format!("Ok(T)/Err({})", self.type_name(ty)),
                None => "Some(T)/None".to_owned(),
            };
            return Err(Error::at(
                format!(
                    "operator ? requires a function returning a matching {required} enum, got {}",
                    self.type_name(self.return_type)
                ),
                span,
            ));
        };
        Ok((
            input.success_type,
            HirExprKind::Try {
                value: Box::new(value),
                success_tag: input.success_tag,
                failure_tag: input.failure_tag,
                error_type: input.error_type,
                return_tag: output.failure_tag,
                return_type: self.return_type,
            },
        ))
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
            if matches!(ty, Type::Buffer(_) | Type::Slice(_)) {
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
                expected.accepts(arg.ty);
            if !compatible {
                return Err(Error::at(
                    format!(
                        "{name} argument {} expects {}, got {}",
                        index + 1,
                        if *expected == Type::CStr
                            && self
                                .mono
                                .decls
                                .iter()
                                .any(|f| f.name == name && f.body.is_none())
                        {
                            "cstr".to_owned()
                        } else {
                            self.type_name(*expected)
                        },
                        self.type_name(arg.ty)
                    ),
                    arg.span.clone(),
                ));
            }
        }
        Ok(())
    }

    fn register_library(&mut self, name: &str, span: &Range<usize>) -> Result<()> {
        use Type::{Bool, CStr, I64};
        if self.mono.signatures.contains_key(name) {
            return Ok(());
        }
        let (params, result) = match name {
            "push.u8" => (vec![Type::Buffer(Elem::U8), I64], I64),
            "pop.u8" | "clear.u8" => (vec![Type::Buffer(Elem::U8)], I64),
            "push" => (vec![Type::Buffer(Elem::I64), I64], I64),
            "pop" | "clear" => (vec![Type::Buffer(Elem::I64)], I64),
            "inflate_raw" => (vec![Type::Slice(Elem::U8), Type::Buffer(Elem::U8)], I64),
            "par_sum" | "par_sum_by" | "par_sum_with" => {
                if name == "par_sum_with" {
                    let callback = self.mono.structs.function_type(Signature {
                        params: vec![I64, Type::Slice(Elem::I64)],
                        result: I64,
                    });
                    (vec![Type::Slice(Elem::I64), I64, I64, I64, callback], I64)
                } else {
                    let callback = self.mono.structs.function_type(Signature {
                        params: vec![I64],
                        result: I64,
                    });
                    let params = if name == "par_sum" {
                        vec![I64, I64, I64, callback]
                    } else {
                        vec![Type::Slice(Elem::I64), I64, callback]
                    };
                    (params, I64)
                }
            }
            "args_len" => (vec![], I64),
            "arg_at" => (vec![I64], CStr),
            "print" | "println" | "eprintln" => (vec![CStr], I64),
            "exit" => (vec![I64], I64),
            "str_count_byte" | "str_byte_at" | "gpu_levenshtein_sum" => (vec![CStr, I64], I64),
            "int_to_str" => (vec![I64], CStr),
            "str_len" => (vec![CStr], I64),
            "str_eq" | "str_starts_with" | "str_ends_with" => (vec![CStr, CStr], Bool),
            "str_find" => (vec![CStr, CStr], I64),
            "str_concat" => (vec![CStr, CStr], CStr),
            "str_slice" => (vec![CStr, I64, I64], CStr),
            "parse_int" | "read_file" | "read_line" | "write_file" => {
                if !self.mono.structs.builtin_result {
                    return Err(Error::at(
                        format!("{name} requires the built-in Result type"),
                        span.clone(),
                    ));
                }
                let (params, ok) = match name {
                    "parse_int" => (vec![CStr], I64),
                    "read_file" => (vec![CStr], CStr),
                    "read_line" => (vec![], CStr),
                    _ => (vec![CStr, CStr], I64),
                };
                let result = self
                    .mono
                    .structs
                    .instantiate("Result", &[ok, CStr], span.clone())?;
                (params, result)
            }
            _ => unreachable!(),
        };
        if matches!(
            name,
            "args_len"
                | "arg_at"
                | "print"
                | "println"
                | "eprintln"
                | "exit"
                | "read_file"
                | "read_line"
                | "write_file"
                | "gpu_levenshtein_sum"
        ) {
            self.mono
                .declared
                .insert(name.into(), BTreeSet::from([self.mono.effect_ids["io"]]));
        }
        let signature = Signature { params, result };
        self.mono
            .structs
            .runtime
            .insert(name.into(), signature.clone());
        self.mono.signatures.insert(name.into(), signature);
        Ok(())
    }

    fn lower_call(
        &mut self,
        name: &str,
        field: Option<&Range<usize>>,
        type_args: &[ParamType],
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: String,
        span: Range<usize>,
        allow_buffer_alloc: bool,
    ) -> Result<(Type, HirExprKind)> {
        let mut lowered = self.lower_args(args, scopes, &id)?;
        if let Some(field_span) = field {
            let receiver = &lowered[0];
            if let Ok(field) = self
                .mono
                .structs
                .field(receiver.ty, name, field_span.clone())
            {
                if matches!(field.ty, Type::Fn(_)) {
                    let callee = HirExpr {
                        id: format!("{id}.callee"),
                        ty: field.ty,
                        span: receiver.span.start..field_span.end,
                        kind: HirExprKind::Field(Box::new(lowered.remove(0)), field.offset),
                    };
                    return self.indirect_call(name, callee, lowered, span);
                }
            }
        } else if scopes.iter().any(|scope| scope.contains_key(name))
            || self.outer_locals.contains(name)
        {
            if !type_args.is_empty() {
                return Err(Error::at(
                    format!("function value {name} is not generic"),
                    span,
                ));
            }
            let name_span = span.start..span.start + name.len();
            let (ty, kind) = self.lower_name(name, scopes, name_span.clone())?;
            let callee = HirExpr {
                id: format!("{id}.callee"),
                ty,
                kind,
                span: name_span,
            };
            return self.indirect_call(name, callee, lowered, span);
        }
        match name {
            _ if pure_i64_binary(name).is_some() => {
                let op = pure_i64_binary(name).expect("guard checked above");
                if !type_args.is_empty() {
                    return Err(Error::at(format!("function {name} is not generic"), span));
                }
                if args.len() != 2 {
                    return Err(Error::at(
                        format!("{name} expects 2 arguments, got {}", args.len()),
                        span,
                    ));
                }
                for (index, arg) in lowered.iter().enumerate() {
                    if arg.ty != Type::I64 {
                        return Err(Error::at(
                            format!(
                                "{name} argument {} expects i64, got {}",
                                index + 1,
                                self.type_name(arg.ty)
                            ),
                            arg.span.clone(),
                        ));
                    }
                }
                let mut lowered = lowered.into_iter();
                let left = lowered.next().expect("arity checked above");
                let right = lowered.next().expect("arity checked above");
                Ok((
                    Type::I64,
                    HirExprKind::Binary(op, Box::new(left), Box::new(right)),
                ))
            }
            "bytes_of" => {
                if !type_args.is_empty() || lowered.len() != 1 || lowered[0].ty != Type::CStr {
                    return Err(Error::at("bytes_of expects one str argument", span));
                }
                self.register_library("str_len", &span)?;
                Ok((Type::Slice(Elem::U8), HirExprKind::BytesOf(Box::new(lowered.remove(0)))))
            }
            "buffer" | "bytes" => {
                if !type_args.is_empty() {
                    return Err(Error::at(format!("function {name} is not generic"), span));
                }
                if !allow_buffer_alloc {
                    return Err(Error::at(
                        "buffer allocation must initialize a let or mut binding directly",
                        span,
                    ));
                }
                if args.len() != 2 {
                    return Err(Error::at(
                        format!("{name} expects 2 arguments, got {}", args.len()),
                        span,
                    ));
                }
                for (label, arg) in ["length", "fill"].iter().zip(&lowered) {
                    if arg.ty != Type::I64 {
                        return Err(Error::at(
                            format!("{name} {label} expects i64, got {}", self.type_name(arg.ty)),
                            arg.span.clone(),
                        ));
                    }
                }
                let mut lowered = lowered.into_iter();
                let len = lowered.next().expect("length checked above");
                let fill = lowered.next().expect("fill checked above");
                Ok((
                    Type::Buffer(if name == "bytes" { Elem::U8 } else { Elem::I64 }),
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
                let value = lowered.into_iter().next().expect("length checked above");
                if !matches!(value.ty, Type::Buffer(_) | Type::Slice(_)) {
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
                    return self
                        .lower_generic_call(name, index, &generics, type_args, lowered, span);
                }
                if !type_args.is_empty() {
                    return Err(Error::at(format!("function {name} is not generic"), span));
                }
                let symbol = if mutator_arg(name) == Some(0)
                    && lowered.first().is_some_and(|arg| arg.ty.elem() == Some(Elem::U8))
                {
                    format!("{name}.u8")
                } else {
                    name.to_owned()
                };
                if LIBRARY.contains(&name) {
                    self.register_library(&symbol, &span)?;
                }
                let Some(signature) = self.mono.signatures.get(&symbol).cloned() else {
                    return Err(Error::at(format!("unknown function {name}"), span));
                };
                self.check_callee_effects(name, &span)?;
                self.check_arguments(name, &signature, &lowered, span)?;
                if let Some(index) = mutator_arg(name) {
                    let arg = &lowered[index];
                    let HirExprKind::Var(owner) = &arg.kind else {
                        return Err(Error::at(
                            format!("{name} requires a mutable buffer binding"),
                            arg.span.clone(),
                        ));
                    };
                    if !self.lookup(scopes, owner, arg.span.clone())?.mutable {
                        return Err(Error::at(
                            format!("cannot write through immutable buffer {owner}"),
                            arg.span.clone(),
                        ));
                    }
                }
                if matches!(name, "par_sum" | "par_sum_by" | "par_sum_with") {
                    let map = lowered.last().expect("checked parallel callback");
                    if !matches!(map.kind, HirExprKind::FuncAddr(_)) {
                        return Err(Error::at(
                            format!("{name} requires a named function or a noncapturing lambda"),
                            map.span.clone(),
                        ));
                    }
                }
                Ok((
                    signature.result,
                    HirExprKind::Call(symbol, lowered),
                ))
            }
        }
    }

    /// `perform Effect::op(args)`. The effect must be handled by an enclosing
    /// `handle` or promised by the enclosing declaration's `!` annotation.
    fn lower_perform(
        &mut self,
        effect: &str,
        op: &str,
        args: &[Expr],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let Some(&effect_id) = self.mono.effect_ids.get(effect) else {
            return Err(Error::at(format!("unknown effect {effect}"), span));
        };
        let ops = self.mono.effects[effect_id].ops.clone();
        let Some(op_index) = ops.iter().position(|candidate| candidate.name == op) else {
            return Err(Error::at(format!("unknown operation {effect}::{op}"), span));
        };
        if self.arm_effects.last() == Some(&effect_id) {
            return Err(Error::at(
                format!("{effect}::{op} cannot be performed inside its own handler"),
                span,
            ));
        }
        if !self.handled.contains(&effect_id) && !self.declared_effects.contains(&effect_id) {
            return Err(Error::at(
                format!(
                    "unhandled effect {effect}: {effect}::{op} needs an enclosing handler \
                     or a declared !{effect}"
                ),
                span,
            ));
        }
        let params = ops[op_index].params.clone();
        if args.len() != params.len() {
            return Err(Error::at(
                format!(
                    "{effect}::{op} expects {} arguments, got {}",
                    params.len(),
                    args.len()
                ),
                span,
            ));
        }
        let mut lowered = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            let value = self.lower_expr(arg, scopes, format!("{id}.arg{index}"), false)?;
            if value.ty != params[index] {
                return Err(Error::at(
                    format!(
                        "{effect}::{op} argument {} expects {}, got {}",
                        index + 1,
                        self.type_name(params[index]),
                        self.type_name(value.ty)
                    ),
                    value.span.clone(),
                ));
            }
            lowered.push(value);
        }
        Ok((
            Type::I64,
            HirExprKind::Perform(effect_id, op_index, lowered),
        ))
    }

    /// A call may only cross an effect boundary the caller declares. A handler
    /// arm must not call back into the effect it handles, which would re-enter
    /// its own frame.
    fn check_callee_effects(&self, name: &str, span: &Range<usize>) -> Result<()> {
        let Some(declared) = self.mono.declared.get(name) else {
            return Ok(());
        };
        for &effect in declared {
            let effect_name = &self.mono.effects[effect].name;
            if self.arm_effects.last() == Some(&effect) {
                return Err(Error::at(
                    format!("{name} performs {effect_name}, which the current handler handles"),
                    span.clone(),
                ));
            }
            if self.handled.contains(&effect) || self.declared_effects.contains(&effect) {
                continue;
            }
            return Err(Error::at(
                format!(
                    "{name} performs {effect_name}, which the caller neither handles \
                     nor declares as !{effect_name}"
                ),
                span.clone(),
            ));
        }
        Ok(())
    }

    /// Lower one handler arm into its own function. Arm parameters bind the
    /// operation payload; every other name the arm reads resolves to a frame
    /// slot that the enclosing `handle` initializes and writes back.
    #[allow(clippy::too_many_arguments)]
    fn lower_arm(
        &mut self,
        effect_id: usize,
        effect_name: &str,
        site: usize,
        op_index: usize,
        op: &EffectOp,
        arm: &HandleArm,
        scopes: &[HashMap<String, Binding>],
        captures: &mut Vec<HirCapture>,
        offsets: &mut HashMap<String, usize>,
    ) -> Result<String> {
        if arm.bindings.len() != op.params.len() {
            return Err(Error::at(
                format!(
                    "{effect_name}::{} expects {} handler parameters, got {}",
                    op.name,
                    op.params.len(),
                    arm.bindings.len()
                ),
                arm.span.clone(),
            ));
        }
        let parameters: Vec<&str> = arm.bindings.iter().map(|(name, _)| name.as_str()).collect();
        let free = arm_free_names(&arm.body, &arm.span, &parameters)?;
        let mut arm_scope: HashMap<String, Binding> = HashMap::new();
        arm_scope.insert(
            FRAME_PARAM.to_owned(),
            Binding {
                ty: Type::I64,
                mutable: false,
                capture: None,
            },
        );
        for name in &free {
            if !scopes.iter().any(|scope| scope.contains_key(name))
                && !self.outer_locals.contains(name)
            {
                continue;
            }
            let binding = self.lookup(scopes, name, arm.span.clone())?;
            if binding.ty != Type::I64 {
                return Err(Error::at(
                    format!(
                        "handler arm captures {} binding {name}; only i64 can be captured",
                        self.type_name(binding.ty)
                    ),
                    arm.span.clone(),
                ));
            }
            let offset = match offsets.get(name).copied() {
                Some(offset) => offset,
                None => {
                    let offset = FRAME_CAPTURE_BASE + captures.len();
                    captures.push(HirCapture {
                        name: name.clone(),
                        ty: binding.ty,
                        offset,
                        mutable: binding.mutable,
                    });
                    offsets.insert(name.clone(), offset);
                    offset
                }
            };
            arm_scope.insert(
                name.clone(),
                Binding {
                    ty: binding.ty,
                    mutable: binding.mutable,
                    capture: Some(offset),
                },
            );
        }
        let mut arm_scopes = vec![arm_scope, HashMap::new()];
        for ((name, name_span), ty) in arm.bindings.iter().zip(&op.params) {
            self.bind(&mut arm_scopes, name, *ty, false, name_span.clone())?;
        }
        self.arm_effects.push(effect_id);
        let lowered =
            self.lower_block(&arm.body, &mut arm_scopes, &format!("arm{site}_{op_index}"));
        self.arm_effects.pop();
        let (mut block, ty) = lowered?;
        let (abort, value, tail_span) = match block.tail.take() {
            Some(HirExpr {
                kind: HirExprKind::Resume { value, .. },
                span,
                ..
            }) => (false, *value, span),
            Some(value) => {
                if ty != Type::I64 {
                    return Err(Error::at(
                        format!("handler arm must produce i64, got {}", self.type_name(ty)),
                        arm.span.clone(),
                    ));
                }
                let span = value.span.clone();
                (true, value, span)
            }
            None => {
                return Err(Error::at(
                    "handler arm needs a result or resume(...)",
                    arm.span.clone(),
                ))
            }
        };
        block.tail = Some(HirExpr {
            id: format!("arm{site}_{op_index}.resume"),
            ty: Type::Unit,
            kind: HirExprKind::Resume {
                abort,
                value: Box::new(value),
            },
            span: tail_span,
        });
        let name = format!("{effect_name}${site}${op_index}$arm");
        let mut params = vec![(FRAME_PARAM.to_owned(), Type::I64)];
        for (binding, ty) in arm.bindings.iter().zip(&op.params) {
            params.push((binding.0.clone(), *ty));
        }
        self.mono.signatures.insert(
            name.clone(),
            Signature {
                params: params.iter().map(|(_, ty)| *ty).collect(),
                result: Type::Unit,
            },
        );
        self.mono
            .declared
            .insert(name.clone(), self.declared_effects.clone());
        self.mono.functions.push(HirFunction {
            name: name.clone(),
            params,
            return_type: Type::Unit,
            body: block,
            span: arm.span.clone(),
            may_abort: self.enclosing_may_abort,
        });
        Ok(name)
    }

    /// `handle { body } with { Effect::op(params) => value, ... }`. The named
    /// operations must cover the whole effect, and every arm runs as its own
    /// function so a `perform` can call it from any frame.
    fn lower_handle(
        &mut self,
        body: &Block,
        arms: &[HandleArm],
        scopes: &mut Vec<HashMap<String, Binding>>,
        id: &str,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let Some(first) = arms.first() else {
            return Err(Error::at("handle needs at least one handler arm", span));
        };
        let effect_name = first.effect.clone();
        let Some(&effect_id) = self.mono.effect_ids.get(effect_name.as_str()) else {
            return Err(Error::at(
                format!("unknown effect {effect_name}"),
                first.span.clone(),
            ));
        };
        let ops = self.mono.effects[effect_id].ops.clone();
        let mut chosen: Vec<Option<&HandleArm>> = vec![None; ops.len()];
        for arm in arms {
            if arm.effect != effect_name {
                return Err(Error::at(
                    "handler arms must all handle the same effect",
                    arm.span.clone(),
                ));
            }
            let Some(index) = ops.iter().position(|op| op.name == arm.op) else {
                return Err(Error::at(
                    format!("unknown operation {effect_name}::{}", arm.op),
                    arm.span.clone(),
                ));
            };
            if chosen[index].is_some() {
                return Err(Error::at(
                    format!("duplicate handler arm {effect_name}::{}", arm.op),
                    arm.span.clone(),
                ));
            }
            chosen[index] = Some(arm);
        }
        for (index, op) in ops.iter().enumerate() {
            if chosen[index].is_none() {
                return Err(Error::at(
                    format!("handle must handle {effect_name}::{}", op.name),
                    span,
                ));
            }
        }
        let site = self.mono.handlers[effect_id].len();
        self.mono.handlers[effect_id].push(vec![String::new(); ops.len()]);
        let mut captures: Vec<HirCapture> = Vec::new();
        let mut offsets: HashMap<String, usize> = HashMap::new();
        let mut arm_names = Vec::with_capacity(ops.len());
        for (index, op) in ops.iter().enumerate() {
            let arm = chosen[index].expect("exhaustiveness checked above");
            let name = self.lower_arm(
                effect_id,
                &effect_name,
                site,
                index,
                op,
                arm,
                scopes,
                &mut captures,
                &mut offsets,
            )?;
            self.mono.handlers[effect_id][site][index] = name.clone();
            arm_names.push(name);
        }
        self.handled.push(effect_id);
        let lowered = self.lower_block(body, scopes, &format!("{id}.body"));
        self.handled.pop();
        let (handle_body, ty) = lowered?;
        if ty != Type::I64 {
            return Err(Error::at(
                format!("handle body must produce i64, got {}", self.type_name(ty)),
                body.span.clone(),
            ));
        }
        Ok((
            Type::I64,
            HirExprKind::Handle(Box::new(HirHandle {
                effect: effect_id,
                site,
                body: handle_body,
                captures,
                arms: arm_names,
            })),
        ))
    }

    fn lower_generic_call(
        &mut self,
        name: &str,
        index: usize,
        generics: &[String],
        type_args: &[ParamType],
        lowered: Vec<HirExpr>,
        span: Range<usize>,
    ) -> Result<(Type, HirExprKind)> {
        let decl = self.mono.decls[index];
        if lowered.len() != decl.params.len() {
            return Err(Error::at(
                format!(
                    "{name} expects {} arguments, got {}",
                    decl.params.len(),
                    lowered.len()
                ),
                span,
            ));
        }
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
        self.check_callee_effects(name, &span)?;
        self.check_arguments(name, &signature, &lowered, span)?;
        Ok((signature.result, HirExprKind::Call(mangled, lowered)))
    }
}

/// Free variables of one handler arm body, in first-appearance order. Names
/// that the arm binds itself (parameters, `let`s, loop variables, match
/// payloads) are excluded; everything the arm reads from outside becomes a
/// frame slot.
fn arm_free_names(block: &Block, span: &Range<usize>, parameters: &[&str]) -> Result<Vec<String>> {
    let mut names = Vec::new();
    let mut bound: Vec<HashSet<String>> =
        vec![parameters.iter().map(|name| (*name).to_owned()).collect()];
    free_block(block, &mut bound, &mut names, span, true)?;
    Ok(names)
}

fn free_bound(bound: &[HashSet<String>], name: &str) -> bool {
    bound.iter().any(|scope| scope.contains(name))
}

fn free_block(
    block: &Block,
    bound: &mut Vec<HashSet<String>>,
    names: &mut Vec<String>,
    span: &Range<usize>,
    tail: bool,
) -> Result<()> {
    bound.push(HashSet::new());
    let result = (|| {
        for statement in &block.statements {
            free_stmt(statement, bound, names, span)?;
        }
        if let Some(value) = &block.tail {
            free_expr(value, bound, names, span, tail)?;
        }
        Ok(())
    })();
    bound.pop();
    result
}

fn free_stmt(
    statement: &Stmt,
    bound: &mut Vec<HashSet<String>>,
    names: &mut Vec<String>,
    span: &Range<usize>,
) -> Result<()> {
    match statement {
        Stmt::Let(binding) => {
            free_expr(&binding.value, bound, names, span, false)?;
            bound
                .last_mut()
                .expect("scope pushed by free_block")
                .insert(binding.name.clone());
        }
        Stmt::Assign(assign) => {
            if !free_bound(bound, &assign.name) && !names.contains(&assign.name) {
                names.push(assign.name.clone());
            }
            free_expr(&assign.value, bound, names, span, false)?;
        }
        Stmt::IndexAssign(assign) => {
            if !free_bound(bound, &assign.name) && !names.contains(&assign.name) {
                names.push(assign.name.clone());
            }
            free_expr(&assign.index, bound, names, span, false)?;
            free_expr(&assign.value, bound, names, span, false)?;
        }
        Stmt::While {
            condition, body, ..
        } => {
            free_expr(condition, bound, names, span, false)?;
            free_block(body, bound, names, span, false)?;
        }
        Stmt::For(loop_stmt) => {
            free_expr(&loop_stmt.start, bound, names, span, false)?;
            free_expr(&loop_stmt.end, bound, names, span, false)?;
            bound.push(HashSet::from([loop_stmt.name.clone()]));
            let result = free_block(&loop_stmt.body, bound, names, span, false);
            bound.pop();
            result?;
        }
        Stmt::Break(_) | Stmt::Continue(_) => {}
        Stmt::Eval(eval) => free_expr(&eval.value, bound, names, span, false)?,
    }
    Ok(())
}

fn free_expr(
    expr: &Expr,
    bound: &mut Vec<HashSet<String>>,
    names: &mut Vec<String>,
    span: &Range<usize>,
    tail: bool,
) -> Result<()> {
    match &expr.kind {
        ExprKind::Resume(value) => {
            if !tail {
                return Err(Error::at(
                    "resume must be the last expression of a handler arm",
                    expr.span.clone(),
                ));
            }
            free_expr(value, bound, names, span, false)?;
        }
        ExprKind::Var(name) => {
            if !free_bound(bound, name) && !names.contains(name) {
                names.push(name.clone());
            }
        }
        ExprKind::Variant(_, _, _, args) | ExprKind::Perform(_, _, args) => {
            for arg in args {
                free_expr(arg, bound, names, span, false)?;
            }
        }
        ExprKind::Lambda(..) => {}
        ExprKind::Invoke(callee, args) => {
            free_expr(callee, bound, names, span, false)?;
            for arg in args {
                free_expr(arg, bound, names, span, false)?;
            }
        }
        ExprKind::Call(name, _, args, field) => {
            if field.is_none() && !free_bound(bound, name) && !names.contains(name) {
                names.push(name.clone());
            }
            for arg in args {
                free_expr(arg, bound, names, span, false)?;
            }
        }
        ExprKind::Struct(_, _, fields) => {
            for field in fields {
                free_expr(&field.value, bound, names, span, false)?;
            }
        }
        ExprKind::Match(value, arms) => {
            free_expr(value, bound, names, span, false)?;
            for arm in arms {
                bound.push(arm.bindings.iter().map(|(name, _)| name.clone()).collect());
                let result = free_block(&arm.body, bound, names, span, false);
                bound.pop();
                result?;
            }
        }
        ExprKind::Try(value) | ExprKind::Field(value, _, _) | ExprKind::Unary(_, value) => {
            free_expr(value, bound, names, span, false)?;
        }
        ExprKind::Subslice(base, start, end) => {
            free_expr(base, bound, names, span, false)?;
            free_expr(start, bound, names, span, false)?;
            free_expr(end, bound, names, span, false)?;
        }
        ExprKind::Binary(_, left, right) | ExprKind::Index(left, right) => {
            free_expr(left, bound, names, span, false)?;
            free_expr(right, bound, names, span, false)?;
        }
        ExprKind::If(condition, then_block, else_block) => {
            free_expr(condition, bound, names, span, false)?;
            free_block(then_block, bound, names, span, false)?;
            free_block(else_block, bound, names, span, false)?;
        }
        // A nested `handle` lowers its own arms against its own site, so only
        // its body can capture from this arm.
        ExprKind::Handle(body, _) => free_block(body, bound, names, span, false)?,
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::CStr(_) => {}
    }
    Ok(())
}

/// Which declarations can reach a `perform`. A handler abort leaves each of
/// them through its ordinary return, so their call sites check the abort state.
fn abortable_declarations(decls: &[&Function]) -> HashSet<String> {
    let mut performs = HashSet::new();
    let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
    for declaration in decls {
        let mut scan = SyntaxScan::default();
        if let Some(body) = &declaration.body {
            scan_block(body, &mut scan);
        }
        if scan.performs {
            performs.insert(declaration.name.clone());
        }
        edges.insert(declaration.name.as_str(), scan.calls);
    }
    let mut abortable = performs;
    loop {
        let mut changed = false;
        for (name, callees) in &edges {
            if abortable.contains(*name) {
                continue;
            }
            if callees.iter().any(|callee| abortable.contains(*callee)) {
                abortable.insert((*name).to_owned());
                changed = true;
            }
        }
        if !changed {
            return abortable;
        }
    }
}

#[derive(Default)]
struct SyntaxScan<'a> {
    calls: Vec<&'a str>,
    performs: bool,
}

fn scan_block<'a>(block: &'a Block, scan: &mut SyntaxScan<'a>) {
    for statement in &block.statements {
        match statement {
            Stmt::Let(binding) => scan_expr(&binding.value, scan),
            Stmt::Assign(assign) => scan_expr(&assign.value, scan),
            Stmt::IndexAssign(assign) => {
                scan_expr(&assign.index, scan);
                scan_expr(&assign.value, scan);
            }
            Stmt::While {
                condition, body, ..
            } => {
                scan_expr(condition, scan);
                scan_block(body, scan);
            }
            Stmt::For(loop_stmt) => {
                scan_expr(&loop_stmt.start, scan);
                scan_expr(&loop_stmt.end, scan);
                scan_block(&loop_stmt.body, scan);
            }
            Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::Eval(eval) => scan_expr(&eval.value, scan),
        }
    }
    if let Some(value) = &block.tail {
        scan_expr(value, scan);
    }
}

fn scan_expr<'a>(expr: &'a Expr, scan: &mut SyntaxScan<'a>) {
    match &expr.kind {
        ExprKind::Lambda(..) => {}
        ExprKind::Invoke(callee, args) => {
            scan_expr(callee, scan);
            for arg in args {
                scan_expr(arg, scan);
            }
        }
        ExprKind::Call(name, _, args, _) => {
            // Only declaration names matter; a call to an unknown name keeps
            // its own diagnostic and cannot reach a handler.
            scan.calls.push(name.as_str());
            for arg in args {
                scan_expr(arg, scan);
            }
        }
        ExprKind::Perform(_, _, args) => {
            scan.performs = true;
            for arg in args {
                scan_expr(arg, scan);
            }
        }
        ExprKind::Handle(body, arms) => {
            scan_block(body, scan);
            for arm in arms {
                scan_block(&arm.body, scan);
            }
        }
        ExprKind::Try(value)
        | ExprKind::Resume(value)
        | ExprKind::Field(value, _, _)
        | ExprKind::Unary(_, value) => scan_expr(value, scan),
        ExprKind::Variant(_, _, _, args) => {
            for arg in args {
                scan_expr(arg, scan);
            }
        }
        ExprKind::Struct(_, _, fields) => {
            for field in fields {
                scan_expr(&field.value, scan);
            }
        }
        ExprKind::Subslice(base, start, end) => {
            scan_expr(base, scan);
            scan_expr(start, scan);
            scan_expr(end, scan);
        }
        ExprKind::Binary(_, left, right) | ExprKind::Index(left, right) => {
            scan_expr(left, scan);
            scan_expr(right, scan);
        }
        ExprKind::Match(value, arms) => {
            scan_expr(value, scan);
            for arm in arms {
                scan_block(&arm.body, scan);
            }
        }
        ExprKind::If(condition, then_block, else_block) => {
            scan_expr(condition, scan);
            scan_block(then_block, scan);
            scan_block(else_block, scan);
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::CStr(_)
        | ExprKind::Var(_) => {}
    }
}

fn int_expr(id: String, value: i64) -> HirExpr {
    HirExpr {
        id,
        ty: Type::I64,
        kind: HirExprKind::Int(value),
        span: 0..0,
    }
}

fn var_expr(id: String, name: &str) -> HirExpr {
    HirExpr {
        id,
        ty: Type::I64,
        kind: HirExprKind::Var(name.to_owned()),
        span: 0..0,
    }
}

/// One dispatch function per operation selects the handler arm of the frame the
/// `perform` reached, so a `perform` never needs a function pointer.
fn generate_dispatchers(mono: &mut Mono<'_>) {
    let effects = mono.effects.clone();
    let handlers = mono.handlers.clone();
    let abortable: HashSet<String> = mono
        .functions
        .iter()
        .filter(|function| function.may_abort)
        .map(|function| function.name.clone())
        .collect();
    let declared = mono.declared.clone();
    for (effect_id, effect) in effects.iter().enumerate() {
        if handlers[effect_id].is_empty() {
            continue;
        }
        for (op_index, op) in effect.ops.iter().enumerate() {
            let arms: Vec<(usize, String)> = handlers[effect_id]
                .iter()
                .enumerate()
                .map(|(site, site_arms)| (site, site_arms[op_index].clone()))
                .collect();
            let mut params = vec![(FRAME_PARAM.to_owned(), Type::I64)];
            for index in 0..op.params.len() {
                params.push((format!("$arg{index}"), Type::I64));
            }
            let mut tail = int_expr(format!("{}$fallback", op.dispatch), 0);
            for (site, arm) in arms.iter().rev() {
                let mut args = vec![var_expr(format!("$d{site}.frame"), FRAME_PARAM)];
                for index in 0..op.params.len() {
                    args.push(var_expr(
                        format!("$d{site}.arg{index}"),
                        &format!("$arg{index}"),
                    ));
                }
                let call = HirExpr {
                    id: format!("$d{site}.call"),
                    ty: Type::Unit,
                    kind: HirExprKind::Call(arm.clone(), args),
                    span: 0..0,
                };
                let condition = HirExpr {
                    id: format!("$d{site}.cond"),
                    ty: Type::Bool,
                    kind: HirExprKind::Binary(
                        BinOp::Eq,
                        Box::new(HirExpr {
                            id: format!("$d{site}.site"),
                            ty: Type::I64,
                            kind: HirExprKind::FrameLoad(FRAME_SITE_WORD),
                            span: 0..0,
                        }),
                        Box::new(int_expr(format!("$d{site}.value"), *site as i64)),
                    ),
                    span: 0..0,
                };
                tail = HirExpr {
                    id: format!("$d{site}.if"),
                    ty: Type::I64,
                    kind: HirExprKind::If(
                        Box::new(condition),
                        Box::new(HirBlock {
                            statements: vec![HirStmt::Eval(call)],
                            tail: Some(int_expr(format!("$d{site}.done"), 0)),
                        }),
                        Box::new(HirBlock {
                            statements: Vec::new(),
                            tail: Some(tail),
                        }),
                    ),
                    span: 0..0,
                };
            }
            let may_abort = arms.iter().any(|(_, arm)| abortable.contains(arm));
            let mut arm_declared = BTreeSet::new();
            for (_, arm) in &arms {
                if let Some(set) = declared.get(arm) {
                    arm_declared.extend(set.iter().copied());
                }
            }
            mono.declared.insert(op.dispatch.clone(), arm_declared);
            mono.functions.push(HirFunction {
                name: op.dispatch.clone(),
                params,
                return_type: Type::I64,
                body: HirBlock {
                    statements: Vec::new(),
                    tail: Some(tail),
                },
                span: 0..0,
                may_abort,
            });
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
    lower_modules(&[program], true)
}

pub(super) fn lower_modules(modules: &[&Program], require_main: bool) -> Result<HirProgram> {
    let mut structs = Structs::collect(modules)?;
    let decls: Vec<&Function> = modules
        .iter()
        .flat_map(|module| &module.functions)
        .collect();
    let mut signatures = HashMap::new();
    let mut externs = BTreeMap::new();
    let mut templates = HashMap::new();
    let mut effects: Vec<EffectInfo> = Vec::new();
    let mut effect_ids: HashMap<String, usize> = HashMap::new();
    for module in modules {
        for declaration in &module.effects {
            if declaration.name == "io" || effect_ids.contains_key(declaration.name.as_str()) {
                return Err(Error::at(
                    format!("duplicate effect {}", declaration.name),
                    declaration.name_span.clone(),
                ));
            }
            if declaration.ops.is_empty() {
                return Err(Error::at(
                    "effect must declare at least one operation",
                    declaration.name_span.clone(),
                ));
            }
            let mut ops: Vec<EffectOp> = Vec::new();
            for op in &declaration.ops {
                if ops.iter().any(|candidate| candidate.name == op.name) {
                    return Err(Error::at(
                        format!("duplicate operation {}::{}", declaration.name, op.name),
                        op.name_span.clone(),
                    ));
                }
                let mut params = Vec::with_capacity(op.params.len());
                for param in &op.params {
                    let ty = structs.resolve(&param.ty, &HashMap::new(), param.ty_span.clone())?;
                    if ty != Type::I64 {
                        return Err(Error::at(
                            "effect operation parameters must be i64",
                            param.ty_span.clone(),
                        ));
                    }
                    params.push(ty);
                }
                let result =
                    structs.resolve(&op.return_type, &HashMap::new(), op.return_span.clone())?;
                if result != Type::I64 {
                    return Err(Error::at(
                        "effect operation results must be i64",
                        op.return_span.clone(),
                    ));
                }
                ops.push(EffectOp {
                    name: op.name.clone(),
                    params,
                    dispatch: format!("{}${}$dispatch", declaration.name, op.name),
                });
            }
            effect_ids.insert(declaration.name.clone(), effects.len());
            effects.push(EffectInfo {
                name: declaration.name.clone(),
                ops,
            });
        }
    }
    // Host I/O has no user-dispatchable operations.
    let io = effects.len();
    effect_ids.insert("io".into(), io);
    effects.push(EffectInfo {
        name: "io".into(),
        ops: Vec::new(),
    });
    let effect_count = effects.len();
    let mut declared: HashMap<String, BTreeSet<usize>> = HashMap::new();
    for (index, function) in decls.iter().enumerate() {
        if builtin(&function.name) || function.name.starts_with("sangc_v2_rt_") {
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
        if function.body.is_some() {
            let mut declared_effects = BTreeSet::new();
            for (name, span) in &function.effects {
                let Some(&effect) = effect_ids.get(name.as_str()) else {
                    return Err(Error::at(format!("unknown effect {name}"), span.clone()));
                };
                if !declared_effects.insert(effect) {
                    return Err(Error::at(format!("duplicate effect {name}"), span.clone()));
                }
            }
            if function.name == "main" && declared_effects.iter().any(|&id| id != io) {
                return Err(Error::at(
                    "main cannot declare effects other than !io: handle them here instead",
                    function.name_span.clone(),
                ));
            }
            declared.insert(function.name.clone(), declared_effects);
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
            if let Some((name, span)) = function.effects.first() {
                return Err(Error::at(
                    format!("extern function cannot declare !{name}"),
                    span.clone(),
                ));
            }
            let external = ExternSignature { params, result };
            signatures.insert(function.name.clone(), external.signature());
            externs.insert(function.name.clone(), external);
            declared.insert(function.name.clone(), BTreeSet::new());
            continue;
        }
        let result = structs.resolve(
            &function.return_type,
            &HashMap::new(),
            function.return_span.clone(),
        )?;
        if result.is_slice() {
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
    let abortable = abortable_declarations(&decls);
    let mut mono = Mono {
        structs,
        signatures,
        templates,
        decls,
        functions: Vec::new(),
        pending: VecDeque::new(),
        instances: HashMap::new(),
        effects,
        effect_ids,
        declared,
        handlers: vec![Vec::new(); effect_count],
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
        let declared_effects = mono
            .declared
            .get(&function.name)
            .cloned()
            .unwrap_or_default();
        let enclosing_may_abort = abortable.contains(function.name.as_str());
        let lowered = {
            let mut lowering = Lowering {
                mono: &mut mono,
                return_type: signature.result,
                subst: HashMap::new(),
                declared_effects,
                handled: Vec::new(),
                arm_effects: Vec::new(),
                loop_handler_depth: None,
                enclosing_may_abort,
                outer_locals: HashSet::new(),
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
        let declared_effects = mono
            .declared
            .get(&function.name)
            .cloned()
            .unwrap_or_default();
        let enclosing_may_abort = abortable.contains(function.name.as_str());
        let lowered = {
            let mut lowering = Lowering {
                mono: &mut mono,
                return_type: signature.result,
                subst,
                declared_effects,
                handled: Vec::new(),
                arm_effects: Vec::new(),
                loop_handler_depth: None,
                enclosing_may_abort,
                outer_locals: HashSet::new(),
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
    } else if require_main {
        return Err(Error::new("missing fn main"));
    }
    generate_dispatchers(&mut mono);
    Ok(HirProgram {
        writes_bytes: reachable_writes_bytes(&mono.functions),
        functions: mono.functions,
        externs,
        structs: mono.structs,
        effects: mono.effects,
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
        may_abort: lowering.enclosing_may_abort,
    }))
}

/// What one function body does on its own, before any call edge is followed.
#[derive(Default)]
struct Effects {
    calls: HashSet<String>,
    addresses: HashSet<(Type, String)>,
    invoked: HashSet<Type>,
    writes_bytes: bool,
    dispatches: bool,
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
            HirStmt::Break(_) | HirStmt::Continue(_) => {}
            HirStmt::Eval(value) => expr_effects(value, effects),
            HirStmt::FrameStore { value, .. } => expr_effects(value, effects),
        }
    }
    if let Some(tail) = &block.tail {
        expr_effects(tail, effects);
    }
}

fn expr_effects(expr: &HirExpr, effects: &mut Effects) {
    match &expr.kind {
        HirExprKind::FuncAddr(name) => {
            effects.addresses.insert((expr.ty, name.clone()));
        }
        HirExprKind::CallIndirect(callee, args) => {
            effects.invoked.insert(callee.ty);
            expr_effects(callee, effects);
            for arg in args {
                expr_effects(arg, effects);
            }
        }
        HirExprKind::Call(name, args) => {
            if matches!(name.as_str(), "print" | "println" | "eprintln" | "exit") {
                effects.writes_bytes = true;
            }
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
        HirExprKind::Try { value, .. }
        | HirExprKind::Field(value, _)
        | HirExprKind::Unary(_, value)
        | HirExprKind::BytesOf(value)
        | HirExprKind::Len(value)
        | HirExprKind::Arg(value) => expr_effects(value, effects),
        HirExprKind::Subslice(base, start, end) => {
            expr_effects(base, effects);
            expr_effects(start, effects);
            expr_effects(end, effects);
        }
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
        HirExprKind::Perform(_, _, args) => {
            effects.dispatches = true;
            for arg in args {
                expr_effects(arg, effects);
            }
        }
        HirExprKind::Handle(handle) => {
            // The arms are separate functions, so reachability has to follow the
            // handle to the code they run.
            effects.calls.extend(handle.arms.iter().cloned());
            block_effects(&handle.body, effects);
        }
        HirExprKind::Resume { value, .. } => expr_effects(value, effects),
        HirExprKind::Int(_)
        | HirExprKind::Float(_)
        | HirExprKind::Bool(_)
        | HirExprKind::CStr(_)
        | HirExprKind::Var(_)
        | HirExprKind::FrameLoad(_)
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
    // Taking an address alone cannot write bytes. Follow possible targets
    // once both their address and a call of that type are reachable.
    let mut addresses: HashMap<Type, Vec<&str>> = HashMap::new();
    let mut invoked = HashSet::new();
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
        for &(ty, ref target) in &effect.addresses {
            if invoked.contains(&ty) {
                pending.push(target);
            } else {
                addresses.entry(ty).or_default().push(target);
            }
        }
        for &ty in &effect.invoked {
            if invoked.insert(ty) {
                pending.extend(addresses.remove(&ty).unwrap_or_default());
            }
        }
    }
    false
}

impl HirProgram {
    /// Only functions that can allocate runtime strings need loop regions.
    /// Indirect calls and effect dispatch may reach code outside the static
    /// call graph, so keep their regions whenever the program can allocate.
    pub(super) fn string_allocators(&self) -> HashSet<&str> {
        let mut pending: Vec<&str> = [
            "str_concat",
            "str_slice",
            "int_to_str",
            "parse_int",
            "read_file",
            "read_line",
            "write_file",
        ]
        .into_iter()
        .filter(|name| self.structs.runtime.contains_key(*name))
        .collect();
        if pending.is_empty() {
            return HashSet::new();
        }
        let effects = function_effects(&self.functions);
        let mut callers: HashMap<&str, Vec<&str>> = HashMap::new();
        for (&name, effect) in &effects {
            if effect.dispatches || !effect.invoked.is_empty() {
                pending.push(name);
            }
            for target in &effect.calls {
                callers.entry(target).or_default().push(name);
            }
        }
        let mut marked = HashSet::new();
        while let Some(target) = pending.pop() {
            if marked.insert(target) {
                if let Some(next) = callers.get(target) {
                    pending.extend(next);
                }
            }
        }
        marked
    }

    pub(super) fn required_externs(&self) -> BTreeMap<String, ExternSignature> {
        self.called_externs()
            .into_iter()
            .map(|name| (name.to_owned(), self.externs[name].clone()))
            .collect()
    }

    /// Extern symbols called from any function body. A declaration alone is not
    /// a use, and an unreachable caller still binds its symbol at link time.
    pub fn called_externs(&self) -> BTreeSet<&str> {
        let mut called = BTreeSet::new();
        if self.externs.is_empty() {
            return called;
        }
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
