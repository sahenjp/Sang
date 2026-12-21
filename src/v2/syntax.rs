use super::error::{Error, Result};
use super::token::{lex, Token, TokenKind};
use std::ops::Range;

/// Decode only explicit e"..." expression literals. Ordinary strings,
/// module paths and ABI names keep their original backslash semantics.
fn string_literal(token: &Token) -> Result<String> {
    if token.kind == TokenKind::Quoted {
        return Ok(token.text[1..token.text.len() - 1].to_owned());
    }
    let text = &token.text[2..token.text.len() - 1];
    let mut output = String::with_capacity(text.len());
    let mut chars = text.char_indices();
    while let Some((index, ch)) = chars.next() {
        if ch != '\\' {
            output.push(ch);
            continue;
        }
        let start = token.span.start + 2 + index;
        let Some((_, code)) = chars.next() else {
            return Err(Error::at("unfinished string escape", start..start + 1));
        };
        output.push(match code {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '"' => '"',
            '\\' => '\\',
            'u' => {
                let invalid = || {
                    Error::at(
                        "expected a Unicode scalar escape like \\u{1F34E}",
                        start..start + 2,
                    )
                };
                if !matches!(chars.next(), Some((_, '{'))) {
                    return Err(invalid());
                }
                let mut scalar = 0;
                let mut digits = 0;
                loop {
                    let (_, digit) = chars.next().ok_or_else(invalid)?;
                    if digit == '}' && digits > 0 {
                        break;
                    }
                    if digits == 6 {
                        return Err(invalid());
                    }
                    scalar = scalar * 16 + digit.to_digit(16).ok_or_else(invalid)?;
                    digits += 1;
                }
                if scalar == 0 {
                    return Err(Error::at("strings cannot contain NUL", start..start + 2));
                }
                char::from_u32(scalar).ok_or_else(invalid)?
            }
            _ => {
                return Err(Error::at(
                    "unknown string escape",
                    start..start + 1 + code.len_utf8(),
                ))
            }
        });
    }
    Ok(output)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub imports: Vec<Import>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub effects: Vec<EffectDef>,
    pub functions: Vec<Function>,
}

/// `effect Fail { op fail(code i64) i64 }` declares one operation per handler
/// slot. Every operation carries `i64` values only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectDef {
    pub name: String,
    pub name_span: Range<usize>,
    pub ops: Vec<OpDef>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDef {
    pub name: String,
    pub name_span: Range<usize>,
    pub params: Vec<Param>,
    pub return_type: ParamType,
    pub return_span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandleArm {
    pub effect: String,
    pub op: String,
    pub bindings: Vec<(String, Range<usize>)>,
    pub span: Range<usize>,
    pub body: Block,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Import {
    pub path: String,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumDef {
    pub name: String,
    pub name_span: Range<usize>,
    /// Generic parameters in declaration order; empty for a plain enum.
    pub generics: Vec<(String, Range<usize>)>,
    pub variants: Vec<VariantDef>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VariantDef {
    pub name: String,
    pub span: Range<usize>,
    pub payload: Vec<(ParamType, Range<usize>)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchArm {
    /// None denotes the wildcard pattern.
    pub pattern: Option<(String, String)>,
    pub bindings: Vec<(String, Range<usize>)>,
    pub span: Range<usize>,
    pub body: Block,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDef {
    pub name: String,
    pub name_span: Range<usize>,
    /// Generic parameters in declaration order; empty for a plain struct.
    pub generics: Vec<(String, Range<usize>)>,
    pub fields: Vec<Param>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub name_span: Range<usize>,
    /// Generic parameters in declaration order; empty for a plain function.
    pub generics: Vec<(String, Range<usize>)>,
    pub params: Vec<Param>,
    pub return_type: ParamType,
    pub return_span: Range<usize>,
    /// Declared effects from a trailing `!Name, Other` annotation.
    pub effects: Vec<(String, Range<usize>)>,
    /// Only an extern "C" declaration has no body.
    pub body: Option<Block>,
    pub span: Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    I64,
    U8,
}

impl Elem {
    pub fn width(self) -> i64 {
        match self {
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamType {
    I64,
    F64,
    Slice(Elem),
    Fn(Vec<ParamType>, Box<ParamType>),
    /// A plain name: a declared type, or a generic parameter in scope.
    Named(String),
    /// A generic instantiation such as `Box<i64>` or `Maybe<T>`.
    Apply(String, Vec<ParamType>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub span: Range<usize>,
    pub ty: ParamType,
    pub ty_span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub statements: Vec<Stmt>,
    pub tail: Option<Expr>,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stmt {
    Let(Let),
    Assign(Assign),
    IndexAssign(IndexAssign),
    For(For),
    Break(Range<usize>),
    Continue(Range<usize>),
    While {
        condition: Expr,
        body: Block,
        span: Range<usize>,
    },
    Eval(Eval),
}

impl Stmt {
    pub fn span(&self) -> Range<usize> {
        match self {
            Stmt::Let(stmt) => stmt.span.clone(),
            Stmt::Assign(stmt) => stmt.span.clone(),
            Stmt::IndexAssign(stmt) => stmt.span.clone(),
            Stmt::While { span, .. } | Stmt::Break(span) | Stmt::Continue(span) => span.clone(),
            Stmt::For(stmt) => stmt.span.clone(),
            Stmt::Eval(stmt) => stmt.span.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Let {
    pub name: String,
    pub name_span: Range<usize>,
    pub mutable: bool,
    pub annotation: Option<(ParamType, Range<usize>)>,
    pub value: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assign {
    pub fields: Vec<(String, Range<usize>)>,
    pub name: String,
    pub name_span: Range<usize>,
    /// `Some(op)` for a compound assignment such as `name += value`.
    pub op: Option<BinOp>,
    pub value: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexAssign {
    pub name: String,
    pub name_span: Range<usize>,
    pub index: Expr,
    /// `Some(op)` for a compound assignment such as `name[i] += value`.
    pub op: Option<BinOp>,
    pub value: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Eval {
    pub value: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct For {
    pub name: String,
    pub name_span: Range<usize>,
    pub start: Expr,
    pub end: Expr,
    pub body: Block,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldInit {
    pub name: String,
    pub span: Range<usize>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprKind {
    /// `Enum::Variant(payload)`, optionally preceded by explicit type arguments.
    Variant(String, Vec<ParamType>, String, Vec<Expr>),
    Match(Box<Expr>, Vec<MatchArm>),
    Try(Box<Expr>),
    /// `Struct { field: value }`, optionally preceded by explicit type arguments.
    Struct(String, Vec<ParamType>, Vec<FieldInit>),
    Field(Box<Expr>, String, Range<usize>),
    Int(String),
    Float(String),
    Bool(bool),
    CStr(String),
    Var(String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// For a receiver call, the first argument is the receiver and the
    /// final span identifies the possible function-valued field.
    Call(String, Vec<ParamType>, Vec<Expr>, Option<Range<usize>>),
    Invoke(Box<Expr>, Vec<Expr>),
    Lambda(Vec<Param>, Option<ParamType>, Box<Block>),
    If(Box<Expr>, Box<Block>, Box<Block>),
    Index(Box<Expr>, Box<Expr>),
    Subslice(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `perform Fail::fail(code)`.
    Perform(String, String, Vec<Expr>),
    /// `handle { body } with { Fail::fail(code) => value }`.
    Handle(Box<Block>, Vec<HandleArm>),
    /// `resume(value)` inside a handler arm.
    Resume(Box<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    Neg,
    ToF64,
    ToI64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl BinOp {
    pub(crate) fn precedence(self) -> u8 {
        match self {
            BinOp::Or => 1,
            BinOp::And => 2,
            BinOp::Eq | BinOp::Ne => 3,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 4,
            BinOp::Add | BinOp::Sub | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => 5,
            BinOp::Mul | BinOp::Div | BinOp::Rem => 6,
        }
    }

    /// The binary operator behind a compound assignment token, if any.
    pub(crate) fn from_assign_token(kind: TokenKind) -> Option<BinOp> {
        match kind {
            TokenKind::PlusEq => Some(BinOp::Add),
            TokenKind::MinusEq => Some(BinOp::Sub),
            TokenKind::StarEq => Some(BinOp::Mul),
            TokenKind::SlashEq => Some(BinOp::Div),
            TokenKind::PercentEq => Some(BinOp::Rem),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Root,
    Import,
    StructDef,
    EnumDef,
    VariantDef,
    VariantExpr,
    MatchExpr,
    TryExpr,
    MatchArm,
    StructExpr,
    FieldExpr,
    Field,
    Function,
    ParamList,
    Param,
    Block,
    LetStmt,
    AssignStmt,
    IndexAssignStmt,
    ForStmt,
    WhileStmt,
    BreakStmt,
    ContinueStmt,
    EvalStmt,
    Literal,
    Variable,
    UnaryExpr,
    BinaryExpr,
    CallExpr,
    LambdaExpr,
    IfExpr,
    IndexExpr,
    ParenExpr,
    EffectDef,
    OpDef,
    PerformExpr,
    HandleExpr,
    HandleArm,
    ResumeExpr,
    Error,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cst {
    pub tokens: Vec<Token>,
    pub root: CstNode,
}

impl Cst {
    /// Reconstruct the exact source from lossless leaf tokens in CST order.
    pub fn source_text(&self) -> String {
        let mut out = String::new();
        self.root.write_tokens(self, &mut out);
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CstNode {
    pub kind: NodeKind,
    pub span: Range<usize>,
    pub children: Vec<CstElement>,
}

impl CstNode {
    fn write_tokens(&self, cst: &Cst, out: &mut String) {
        for child in &self.children {
            match child {
                CstElement::Node(node) => node.write_tokens(cst, out),
                CstElement::Token(index) => out.push_str(&cst.tokens[*index].text),
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CstElement {
    Node(CstNode),
    Token(usize),
}

#[derive(Clone, Debug)]
enum Event {
    Start(NodeKind),
    Token(usize),
    Finish,
}

pub struct Parsed {
    pub program: Program,
    pub cst: Cst,
}

pub fn parse(source: &str) -> Result<Parsed> {
    parse_at(source, 0)
}

/// Give each file a disjoint range of byte offsets before constructing the AST.
pub(super) fn parse_at(source: &str, base: usize) -> Result<Parsed> {
    if source.len() > 1024 * 1024 {
        return Err(Error::new("input exceeds 1 MiB limit"));
    }
    let mut tokens = lex(source);
    if base != 0 {
        for token in &mut tokens {
            token.span = base + token.span.start..base + token.span.end;
        }
    }
    let end = base + source.len();
    const FILE_LIMIT: usize = 16 * 1024;
    const ITEM_LIMIT: usize = 1024;
    let significant: Vec<_> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, token)| (!token.kind.is_trivia()).then_some(i))
        .take(FILE_LIMIT + 1)
        .collect();
    if significant.len() > FILE_LIMIT {
        return Err(Error::at(
            "input exceeds 16384 token limit",
            tokens[significant[FILE_LIMIT]].span.clone(),
        ));
    }
    let mut adjusted_count = significant.len();
    let mut parser = Parser::new(&tokens);
    parser.last_significant_end = base;
    parser.start(NodeKind::Root);
    let mut imports = Vec::new();
    let mut structs = Vec::new();
    let mut enums = Vec::new();
    let mut effects = Vec::new();
    let mut functions = Vec::new();
    loop {
        parser.eat_trivia();
        if parser.is_eof() {
            break;
        }
        // Give each declaration its own bounded token window. In particular,
        // a flat operator chain cannot build a file-sized expression tree.
        let first = significant.partition_point(|&index| index < parser.pos);
        let limit = significant
            .get(first + ITEM_LIMIT)
            .copied()
            .unwrap_or(tokens.len());
        parser.tokens = &tokens[..limit];
        let item_start = tokens[parser.pos].span.clone();
        let mut separators = 0;
        let parsed_item = (|| -> Result<()> {
            if tokens[parser.pos].text == "import" {
                parser.start(NodeKind::Import);
                parser.bump();
                let path = parser.expect(TokenKind::Quoted, "quoted module path")?;
                imports.push(Import {
                    path: path.text[1..path.text.len() - 1].to_owned(),
                    span: path.span.clone(),
                });
                parser.eat(TokenKind::Semicolon);
                parser.complete();
            } else if parser.at(TokenKind::Fn) || tokens[parser.pos].text == "extern" {
                let function = parser.function()?;
                separators = function
                    .body
                    .as_ref()
                    .map_or(0, missing_semicolons_in_block);
                functions.push(function);
            } else if parser.at(TokenKind::Struct) {
                structs.push(parser.struct_def()?);
            } else if parser.at(TokenKind::Enum) {
                enums.push(parser.enum_def()?);
            } else if parser.at(TokenKind::Effect) {
                effects.push(parser.effect_def()?);
            } else {
                let span = parser.significant_span().unwrap_or(end..end);
                return Err(Error::at(
                    "expected import, fn, extern, struct, enum or effect declaration",
                    span,
                ));
            }
            Ok(())
        })();
        if limit < tokens.len() && parsed_item.is_err() && parser.significant_index(0).is_none() {
            return Err(Error::at(
                "declaration exceeds 1024 token limit",
                item_start,
            ));
        }
        parsed_item?;
        parser.tokens = &tokens;
        let consumed = significant.partition_point(|&index| index < parser.pos) - first;
        if consumed + separators > ITEM_LIMIT {
            return Err(Error::at(
                "declaration exceeds 1024 token limit",
                item_start,
            ));
        }
        adjusted_count += separators;
        if adjusted_count > FILE_LIMIT {
            return Err(Error::at("input exceeds 16384 token limit", item_start));
        }
    }
    parser.complete();
    if imports.is_empty()
        && structs.is_empty()
        && enums.is_empty()
        && effects.is_empty()
        && functions.is_empty()
    {
        return Err(Error::new("expected at least one declaration"));
    }
    if parser.pos != tokens.len() {
        let span = tokens
            .get(parser.pos)
            .map(|t| t.span.clone())
            .unwrap_or(end..end);
        return Err(Error::at("unexpected trailing input", span));
    }
    let mut events = parser.events.iter();
    if !matches!(events.next(), Some(Event::Start(NodeKind::Root))) {
        return Err(Error::new("internal missing CST root"));
    }
    let root = build_cst(NodeKind::Root, &tokens, &mut events)?;
    let cst = Cst { tokens, root };
    if cst.source_text() != source {
        return Err(Error::new("internal lossless token mismatch"));
    }
    Ok(Parsed {
        program: Program {
            imports,
            structs,
            enums,
            effects,
            functions,
        },
        cst,
    })
}

fn missing_semicolons_in_block(block: &Block) -> usize {
    block
        .statements
        .iter()
        .map(|stmt| match stmt {
            Stmt::Let(binding) => usize::from(binding.value.span.end == binding.span.end)
                .saturating_add(missing_semicolons_in_expr(&binding.value)),
            Stmt::Assign(assign) => usize::from(assign.value.span.end == assign.span.end)
                .saturating_add(missing_semicolons_in_expr(&assign.value)),
            Stmt::IndexAssign(assign) => usize::from(assign.value.span.end == assign.span.end)
                .saturating_add(missing_semicolons_in_expr(&assign.index))
                .saturating_add(missing_semicolons_in_expr(&assign.value)),
            Stmt::While {
                condition, body, ..
            } => missing_semicolons_in_expr(condition)
                .saturating_add(missing_semicolons_in_block(body)),
            Stmt::For(loop_stmt) => missing_semicolons_in_expr(&loop_stmt.start)
                .saturating_add(missing_semicolons_in_expr(&loop_stmt.end))
                .saturating_add(missing_semicolons_in_block(&loop_stmt.body)),
            Stmt::Break(span) => usize::from(span.len() == "break".len()),
            Stmt::Continue(span) => usize::from(span.len() == "continue".len()),
            Stmt::Eval(eval) => usize::from(eval.value.span.end == eval.span.end)
                .saturating_add(missing_semicolons_in_expr(&eval.value)),
        })
        .sum::<usize>()
        .saturating_add(
            block
                .tail
                .as_ref()
                .map(missing_semicolons_in_expr)
                .unwrap_or(0),
        )
}

fn missing_semicolons_in_expr(expr: &Expr) -> usize {
    match &expr.kind {
        ExprKind::Struct(_, _, fields) => fields
            .iter()
            .map(|field| missing_semicolons_in_expr(&field.value))
            .sum(),
        ExprKind::Try(value) | ExprKind::Field(value, ..) | ExprKind::Unary(_, value) => {
            missing_semicolons_in_expr(value)
        }
        ExprKind::Binary(_, left, right) => {
            missing_semicolons_in_expr(left).saturating_add(missing_semicolons_in_expr(right))
        }
        ExprKind::Lambda(_, _, body) => missing_semicolons_in_block(body),
        ExprKind::Invoke(callee, args) => {
            missing_semicolons_in_expr(callee)
                + args.iter().map(missing_semicolons_in_expr).sum::<usize>()
        }
        ExprKind::Call(_, _, args, _) | ExprKind::Variant(_, _, _, args) => {
            args.iter().map(missing_semicolons_in_expr).sum()
        }
        ExprKind::Match(value, arms) => {
            missing_semicolons_in_expr(value)
                + arms
                    .iter()
                    .map(|arm| missing_semicolons_in_block(&arm.body))
                    .sum::<usize>()
        }
        ExprKind::If(condition, then_block, else_block) => missing_semicolons_in_expr(condition)
            .saturating_add(missing_semicolons_in_block(then_block))
            .saturating_add(missing_semicolons_in_block(else_block)),
        ExprKind::Subslice(base, start, end) => missing_semicolons_in_expr(base)
            + missing_semicolons_in_expr(start) + missing_semicolons_in_expr(end),
        ExprKind::Index(base, index) => {
            missing_semicolons_in_expr(base).saturating_add(missing_semicolons_in_expr(index))
        }
        ExprKind::Perform(_, _, args) => args.iter().map(missing_semicolons_in_expr).sum(),
        ExprKind::Handle(body, arms) => missing_semicolons_in_block(body).saturating_add(
            arms.iter()
                .map(|arm| missing_semicolons_in_block(&arm.body))
                .sum::<usize>(),
        ),
        ExprKind::Resume(value) => missing_semicolons_in_expr(value),
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::CStr(_)
        | ExprKind::Var(_) => 0,
    }
}

fn build_cst<'a>(
    kind: NodeKind,
    tokens: &[Token],
    events: &mut std::slice::Iter<'a, Event>,
) -> Result<CstNode> {
    let mut children = Vec::new();
    let mut start = usize::MAX;
    let mut end = 0usize;
    let mut closed = false;
    while let Some(event) = events.next() {
        match event {
            Event::Start(child_kind) => {
                let child = build_cst(*child_kind, tokens, events)?;
                // Empty parameter lists carry no tokens and have a 0..0 span.
                if !child.span.is_empty() {
                    start = start.min(child.span.start);
                    end = end.max(child.span.end);
                }
                children.push(CstElement::Node(child));
            }
            Event::Token(index) => {
                if let Some(token) = tokens.get(*index) {
                    start = start.min(token.span.start);
                    end = end.max(token.span.end);
                }
                children.push(CstElement::Token(*index));
            }
            Event::Finish => {
                closed = true;
                break;
            }
        }
    }
    if !closed {
        return Err(Error::new("internal unbalanced CST"));
    }
    Ok(CstNode {
        kind,
        span: if start == usize::MAX {
            0..0
        } else {
            start..end
        },
        children,
    })
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    events: Vec<Event>,
    last_significant_end: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        Self {
            tokens,
            pos: 0,
            events: Vec::new(),
            last_significant_end: 0,
            depth: 0,
        }
    }

    fn start(&mut self, kind: NodeKind) {
        self.events.push(Event::Start(kind));
    }

    fn start_at(&mut self, checkpoint: usize, kind: NodeKind) {
        self.events.insert(checkpoint, Event::Start(kind));
    }

    fn complete(&mut self) {
        self.events.push(Event::Finish);
    }

    fn checkpoint(&self) -> usize {
        self.events.len()
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn bump(&mut self) -> Option<&'a Token> {
        let token = self.tokens.get(self.pos)?;
        self.events.push(Event::Token(self.pos));
        if !token.kind.is_trivia() {
            self.last_significant_end = token.span.end;
        }
        self.pos += 1;
        Some(token)
    }

    fn significant_index(&self, mut nth: usize) -> Option<usize> {
        let mut index = self.pos;
        while index < self.tokens.len() {
            if !self.tokens[index].kind.is_trivia() {
                if nth == 0 {
                    return Some(index);
                }
                nth -= 1;
            }
            index += 1;
        }
        None
    }

    fn significant_after(&self, mut index: usize) -> Option<usize> {
        index += 1;
        while index < self.tokens.len() {
            if !self.tokens[index].kind.is_trivia() {
                return Some(index);
            }
            index += 1;
        }
        None
    }

    fn significant_kind(&self, nth: usize) -> Option<TokenKind> {
        self.significant_index(nth)
            .and_then(|i| self.tokens.get(i))
            .map(|t| t.kind)
    }

    fn significant_span(&self) -> Option<Range<usize>> {
        self.significant_index(0)
            .and_then(|i| self.tokens.get(i))
            .map(|t| t.span.clone())
    }

    fn at(&self, kind: TokenKind) -> bool {
        self.significant_kind(0) == Some(kind)
    }

    fn eat_trivia(&mut self) -> bool {
        let mut newline = false;
        while let Some(token) = self.tokens.get(self.pos) {
            if !token.kind.is_trivia() {
                break;
            }
            newline |= token.text.contains('\n') || token.text.contains('\r');
            self.bump();
        }
        newline
    }

    fn expect(&mut self, kind: TokenKind, label: &str) -> Result<&'a Token> {
        self.eat_trivia();
        if self.at(kind) {
            self.eat_trivia();
            return self
                .bump()
                .ok_or_else(|| Error::new(format!("expected {label}")));
        }
        let span = self
            .significant_span()
            .unwrap_or(self.last_significant_end..self.last_significant_end);
        Err(Error::at(format!("expected {label}"), span))
    }

    fn eat(&mut self, kind: TokenKind) -> bool {
        if self.at(kind) {
            self.eat_trivia();
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Range<usize>)> {
        let token = self.expect(TokenKind::Ident, "identifier")?;
        Ok((token.text.clone(), token.span.clone()))
    }

    fn param_type(&mut self) -> Result<(ParamType, Range<usize>)> {
        if self.depth > 256 {
            return Err(Error::new("type nesting exceeds 256 levels"));
        }
        self.depth += 1;
        let result = self.parse_type();
        self.depth -= 1;
        result
    }

    fn parse_type(&mut self) -> Result<(ParamType, Range<usize>)> {
        if self.at(TokenKind::Fn) {
            let start = self.expect(TokenKind::Fn, "fn")?.span.start;
            if !self.at(TokenKind::LParen) {
                return Err(Error::at(
                    "expected ( after fn",
                    start..self.last_significant_end,
                ));
            }
            let params = self.paren_items(|p| Ok(p.param_type()?.0))?;
            let (result, span) = self.param_type()?;
            return Ok((ParamType::Fn(params, Box::new(result)), start..span.end));
        }
        if self.at(TokenKind::Ident) {
            let (name, span) = self.expect_ident()?;
            if self.at(TokenKind::Lt) {
                let args = self.type_args()?;
                let end = self.last_significant_end;
                return Ok((ParamType::Apply(name, args), span.start..end));
            }
            return Ok((ParamType::Named(name), span));
        }
        if self.at(TokenKind::F64Ty) {
            let token = self.expect(TokenKind::F64Ty, "parameter type")?;
            return Ok((ParamType::F64, token.span.clone()));
        }
        if self.at(TokenKind::I64Ty) {
            let token = self.expect(TokenKind::I64Ty, "parameter type")?.clone();
            return Ok((ParamType::I64, token.span));
        }
        if self.at(TokenKind::LBracket) {
            let open = self.expect(TokenKind::LBracket, "[")?.clone();
            let elem = if self.eat(TokenKind::I64Ty) {
                Elem::I64
            } else {
                let token = self.expect(TokenKind::Ident, "i64 or u8 slice element type")?;
                if token.text != "u8" {
                    return Err(Error::at("expected i64 or u8 slice element type", token.span.clone()));
                }
                Elem::U8
            };
            let close = self.expect(TokenKind::RBracket, "]")?.clone();
            return Ok((ParamType::Slice(elem), open.span.start..close.span.end));
        }
        let span = self
            .significant_span()
            .unwrap_or(self.last_significant_end..self.last_significant_end);
        Err(Error::at("expected type", span))
    }

    /// `Type<A, B>` argument lists. `>>` lexes as two `>` tokens, so nesting
    /// closes without further handling.
    fn type_args(&mut self) -> Result<Vec<ParamType>> {
        self.expect(TokenKind::Lt, "<")?;
        let mut args = Vec::new();
        loop {
            let (ty, _) = self.param_type()?;
            args.push(ty);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::Gt, ">")?;
        Ok(args)
    }

    /// Generic parameter list in a declaration, empty when absent.
    fn generic_params(&mut self) -> Result<Vec<(String, Range<usize>)>> {
        let mut params = Vec::new();
        if !self.at(TokenKind::Lt) {
            return Ok(params);
        }
        self.expect(TokenKind::Lt, "<")?;
        loop {
            params.push(self.expect_ident()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::Gt, ">")?;
        Ok(params)
    }

    fn item_separator(&mut self, items: &str) -> Result<()> {
        let newline = self.eat_trivia();
        if self.eat(TokenKind::Comma) || newline || self.at(TokenKind::RBrace) {
            return Ok(());
        }
        Err(Error::at(
            format!("expected comma or newline between {items}"),
            self.significant_span()
                .unwrap_or(self.last_significant_end..self.last_significant_end),
        ))
    }

    fn struct_def(&mut self) -> Result<StructDef> {
        self.start(NodeKind::StructDef);
        self.expect(TokenKind::Struct, "struct")?;
        let (name, name_span) = self.expect_ident()?;
        let generics = self.generic_params()?;
        self.expect(TokenKind::LBrace, "{")?;
        let mut fields = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::Field);
            let (name, span) = self.expect_ident()?;
            let (ty, ty_span) = self.param_type()?;
            fields.push(Param {
                name,
                span,
                ty,
                ty_span,
            });
            self.complete();
            self.item_separator("fields")?;
        }
        self.expect(TokenKind::RBrace, "}")?;
        self.complete();
        Ok(StructDef {
            name,
            name_span,
            generics,
            fields,
        })
    }

    fn payload<T>(&mut self, mut parse: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let mut items = Vec::new();
        if self.eat(TokenKind::LParen) {
            loop {
                items.push(parse(self)?);
                if !self.eat(TokenKind::Comma) || self.at(TokenKind::RParen) {
                    break;
                }
            }
            self.expect(TokenKind::RParen, ")")?;
        }
        Ok(items)
    }

    /// A parenthesized item list that may be empty, as `perform E::op()` and
    /// `E::op() => ...` both allow.
    fn paren_items<T>(&mut self, mut parse: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        let mut items = Vec::new();
        if !self.eat(TokenKind::LParen) {
            return Ok(items);
        }
        if self.at(TokenKind::RParen) {
            self.expect(TokenKind::RParen, ")")?;
            return Ok(items);
        }
        loop {
            items.push(parse(self)?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen, ")")?;
        Ok(items)
    }

    fn enum_def(&mut self) -> Result<EnumDef> {
        self.start(NodeKind::EnumDef);
        self.expect(TokenKind::Enum, "enum")?;
        let (name, name_span) = self.expect_ident()?;
        let generics = self.generic_params()?;
        self.expect(TokenKind::LBrace, "{")?;
        let mut variants = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::VariantDef);
            let (name, span) = self.expect_ident()?;
            let payload = self.payload(Self::param_type)?;
            variants.push(VariantDef {
                name,
                span,
                payload,
            });
            self.complete();
            self.item_separator("variants")?;
        }
        self.expect(TokenKind::RBrace, "}")?;
        self.complete();
        Ok(EnumDef {
            name,
            name_span,
            generics,
            variants,
        })
    }

    fn function(&mut self) -> Result<Function> {
        self.start(NodeKind::Function);
        let start = self.tokens[self.pos].span.start;
        let external = self.eat(TokenKind::Ident);
        if external {
            let abi = self.expect(TokenKind::Quoted, r#""C""#)?;
            if abi.text != r#""C""# {
                return Err(Error::at("only the C ABI is supported", abi.span.clone()));
            }
        }
        self.expect(TokenKind::Fn, "fn")?;
        let (name, name_span) = self.expect_ident()?;
        let generics = self.generic_params()?;
        let params = self.parameter_list()?;
        let (return_type, return_span) = self.param_type()?;
        let effects = self.effect_annotation()?;
        let body = if external {
            if self.at(TokenKind::LBrace) {
                return Err(Error::at(
                    "extern function cannot have a body",
                    self.significant_span().unwrap(),
                ));
            }
            self.eat(TokenKind::Semicolon);
            None
        } else {
            Some(self.block()?)
        };
        let end = self.last_significant_end;
        self.complete();
        Ok(Function {
            name,
            name_span,
            generics,
            params,
            return_type,
            return_span,
            effects,
            body,
            span: start..end,
        })
    }

    /// `(a, b i64)` shared by function declarations and effect operations.
    fn parameter_list(&mut self) -> Result<Vec<Param>> {
        self.expect(TokenKind::LParen, "(")?;
        self.parameters_until(TokenKind::RParen, ")")
    }

    fn parameters_until(&mut self, close: TokenKind, label: &str) -> Result<Vec<Param>> {
        self.start(NodeKind::ParamList);
        let mut params = Vec::new();
        if !self.at(close) {
            loop {
                self.start(NodeKind::Param);
                let (first_name, first_span) = self.expect_ident()?;
                let mut names = vec![(first_name, first_span)];
                while self.at(TokenKind::Comma) {
                    self.eat(TokenKind::Comma);
                    names.push(self.expect_ident()?);
                }
                let (ty, type_span) = self.param_type()?;
                for (param_name, param_span) in names {
                    params.push(Param {
                        name: param_name,
                        span: param_span,
                        ty: ty.clone(),
                        ty_span: type_span.clone(),
                    });
                }
                self.complete();
                if !self.eat(TokenKind::Comma) {
                    break;
                }
                if self.at(close) {
                    let span = self.significant_span().unwrap_or_else(|| type_span.clone());
                    return Err(Error::at("trailing comma in parameter list", span));
                }
            }
        }
        self.complete();
        self.expect(close, label)?;
        Ok(params)
    }

    /// A trailing `!Fail, State` after the return type; empty for a pure
    /// function.
    fn effect_annotation(&mut self) -> Result<Vec<(String, Range<usize>)>> {
        let mut effects = Vec::new();
        if !self.at(TokenKind::Bang) {
            return Ok(effects);
        }
        self.expect(TokenKind::Bang, "!")?;
        loop {
            effects.push(self.expect_ident()?);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(effects)
    }

    fn effect_def(&mut self) -> Result<EffectDef> {
        self.start(NodeKind::EffectDef);
        self.expect(TokenKind::Effect, "effect")?;
        let (name, name_span) = self.expect_ident()?;
        self.expect(TokenKind::LBrace, "{")?;
        let mut ops = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::OpDef);
            self.expect(TokenKind::Op, "op")?;
            let (op_name, op_span) = self.expect_ident()?;
            let params = self.parameter_list()?;
            let (return_type, return_span) = self.param_type()?;
            ops.push(OpDef {
                name: op_name,
                name_span: op_span,
                params,
                return_type,
                return_span,
            });
            self.complete();
            self.item_separator("operations")?;
        }
        self.expect(TokenKind::RBrace, "}")?;
        self.complete();
        Ok(EffectDef {
            name,
            name_span,
            ops,
        })
    }

    /// `perform Fail::fail(1)`.
    fn perform_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::PerformExpr);
        let start = self.expect(TokenKind::Perform, "perform")?.span.start;
        let (effect, _) = self.expect_ident()?;
        self.expect(TokenKind::ColonColon, "::")?;
        let (op, _) = self.expect_ident()?;
        let args = self.paren_items(|p| p.expr(0, false))?;
        let end = self.last_significant_end;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Perform(effect, op, args),
            span: start..end,
        })
    }

    /// `resume(value)`; only meaningful as a handler arm result.
    fn resume_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::ResumeExpr);
        let start = self.expect(TokenKind::Resume, "resume")?.span.start;
        self.expect(TokenKind::LParen, "(")?;
        let value = self.expr(0, false)?;
        let close = self.expect(TokenKind::RParen, ")")?.clone();
        self.complete();
        Ok(Expr {
            kind: ExprKind::Resume(Box::new(value)),
            span: start..close.span.end,
        })
    }

    /// `handle { body } with { Effect::op(params) => value, ... }`.
    fn handle_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::HandleExpr);
        let start = self.expect(TokenKind::Handle, "handle")?.span.start;
        let body = self.block()?;
        self.expect(TokenKind::With, "with")?;
        self.expect(TokenKind::LBrace, "{")?;
        let mut arms = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::HandleArm);
            let (effect, effect_span) = self.expect_ident()?;
            self.expect(TokenKind::ColonColon, "::")?;
            let (op, _) = self.expect_ident()?;
            let bindings = self.paren_items(Self::expect_ident)?;
            let span = effect_span.start..self.last_significant_end;
            self.expect(TokenKind::FatArrow, "=>")?;
            let body = if self.at(TokenKind::LBrace) {
                self.block()?
            } else {
                let tail = self.expr(0, false)?;
                Block {
                    statements: Vec::new(),
                    span: tail.span.clone(),
                    tail: Some(tail),
                }
            };
            arms.push(HandleArm {
                effect,
                op,
                bindings,
                span,
                body,
            });
            self.complete();
            self.item_separator("handler arms")?;
        }
        let end = self.expect(TokenKind::RBrace, "}")?.span.end;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Handle(Box::new(body), arms),
            span: start..end,
        })
    }

    fn finish_statement(&mut self, value_end: usize, label: &str) -> Result<usize> {
        let newline = self.eat_trivia();
        let had_semicolon = self.eat(TokenKind::Semicolon);
        if !had_semicolon && !newline && !self.at(TokenKind::RBrace) {
            let span = self.significant_span().unwrap_or(value_end..value_end);
            return Err(Error::at(
                format!("expected semicolon or newline after {label}"),
                span,
            ));
        }
        Ok(self.last_significant_end)
    }

    fn index_assignment_ahead(&self) -> bool {
        if self.significant_kind(0) != Some(TokenKind::Ident)
            || self.significant_kind(1) != Some(TokenKind::LBracket)
        {
            return false;
        }
        let Some(mut index) = self.significant_index(1) else {
            return false;
        };
        let mut bracket_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        while index < self.tokens.len() {
            let token = &self.tokens[index];
            if !token.kind.is_trivia() {
                match token.kind {
                    TokenKind::LBracket => bracket_depth += 1,
                    TokenKind::RBracket => {
                        bracket_depth = bracket_depth.saturating_sub(1);
                        if bracket_depth == 0 && paren_depth == 0 && brace_depth == 0 {
                            return self
                                .significant_after(index)
                                .and_then(|next| self.tokens.get(next))
                                .is_some_and(|next| {
                                    next.kind == TokenKind::Eq
                                        || BinOp::from_assign_token(next.kind).is_some()
                                });
                        }
                    }
                    TokenKind::LParen => paren_depth += 1,
                    TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                    TokenKind::LBrace => brace_depth += 1,
                    TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
                    TokenKind::Semicolon
                        if bracket_depth == 0 && paren_depth == 0 && brace_depth == 0 =>
                    {
                        return false
                    }
                    _ => {}
                }
            }
            index += 1;
        }
        false
    }

    fn let_stmt(&mut self, mutable: bool) -> Result<Let> {
        self.start(NodeKind::LetStmt);
        let keyword = if mutable {
            self.expect(TokenKind::Mut, "mut")?.clone()
        } else {
            self.expect(TokenKind::Let, "let")?.clone()
        };
        let (name, name_span) = self.expect_ident()?;
        let annotation = if self.at(TokenKind::Eq) {
            None
        } else {
            self.eat(TokenKind::Colon);
            Some(self.param_type()?)
        };
        self.expect(TokenKind::Eq, "=")?;
        let value = self.expr(0, false)?;
        let end = self.finish_statement(value.span.end, "binding")?;
        self.complete();
        Ok(Let {
            name,
            name_span,
            mutable,
            annotation,
            value,
            span: keyword.span.start..end,
        })
    }

    fn assignment_ahead(&self) -> bool {
        if !self.at(TokenKind::Ident) {
            return false;
        }
        let mut next = 1;
        while self.significant_kind(next) == Some(TokenKind::Dot)
            && self.significant_kind(next + 1) == Some(TokenKind::Ident)
        {
            next += 2;
        }
        self.significant_kind(next)
            .is_some_and(|kind| kind == TokenKind::Eq || BinOp::from_assign_token(kind).is_some())
    }

    /// `=` or a compound assignment operator, returning the binary operator
    /// for compound forms.
    fn assignment_operator(&mut self) -> Result<Option<BinOp>> {
        self.eat_trivia();
        let Some(kind) = self.significant_kind(0) else {
            return Err(Error::new("expected = or a compound assignment operator"));
        };
        if kind == TokenKind::Eq {
            self.bump();
            return Ok(None);
        }
        let Some(op) = BinOp::from_assign_token(kind) else {
            let span = self.significant_span().unwrap_or(0..0);
            return Err(Error::at(
                "expected = or a compound assignment operator",
                span,
            ));
        };
        self.bump();
        Ok(Some(op))
    }

    fn assign_stmt(&mut self) -> Result<Assign> {
        self.start(NodeKind::AssignStmt);
        let (name, name_span) = self.expect_ident()?;
        let mut fields = Vec::new();
        while self.eat(TokenKind::Dot) {
            fields.push(self.expect_ident()?);
        }
        let op = self.assignment_operator()?;
        let value = self.expr(0, false)?;
        let end = self.finish_statement(value.span.end, "assignment")?;
        self.complete();
        Ok(Assign {
            fields,
            name,
            name_span: name_span.clone(),
            op,
            value,
            span: name_span.start..end,
        })
    }

    fn index_assign_stmt(&mut self) -> Result<IndexAssign> {
        self.start(NodeKind::IndexAssignStmt);
        let (name, name_span) = self.expect_ident()?;
        self.expect(TokenKind::LBracket, "[")?;
        let index = self.expr(0, false)?;
        self.expect(TokenKind::RBracket, "]")?;
        let op = self.assignment_operator()?;
        let value = self.expr(0, false)?;
        let end = self.finish_statement(value.span.end, "indexed assignment")?;
        self.complete();
        Ok(IndexAssign {
            name,
            name_span: name_span.clone(),
            index,
            op,
            value,
            span: name_span.start..end,
        })
    }

    fn for_stmt(&mut self) -> Result<For> {
        self.start(NodeKind::ForStmt);
        let token = self.expect(TokenKind::For, "for")?.clone();
        let (name, name_span) = self.expect_ident()?;
        self.expect(TokenKind::In, "in")?;
        let start = self.expr(0, false)?;
        self.expect(TokenKind::DotDot, "..")?;
        let end = self.expr(0, true)?;
        let body = self.block()?;
        let mut span_end = body.span.end;
        self.eat_trivia();
        if self.eat(TokenKind::Semicolon) {
            span_end = self.last_significant_end;
        }
        self.complete();
        Ok(For {
            name,
            name_span,
            start,
            end,
            body,
            span: token.span.start..span_end,
        })
    }

    fn block(&mut self) -> Result<Block> {
        self.start(NodeKind::Block);
        let open = self.expect(TokenKind::LBrace, "{")?.clone();
        let mut statements = Vec::new();
        loop {
            self.eat_trivia();
            if self.at(TokenKind::RBrace) {
                let close = self.expect(TokenKind::RBrace, "}")?.clone();
                self.complete();
                return Ok(Block {
                    statements,
                    tail: None,
                    span: open.span.start..close.span.end,
                });
            }
            if self.at(TokenKind::Let) {
                statements.push(Stmt::Let(self.let_stmt(false)?));
                continue;
            }
            if self.at(TokenKind::Mut) {
                statements.push(Stmt::Let(self.let_stmt(true)?));
                continue;
            }
            if self.at(TokenKind::Break) || self.at(TokenKind::Continue) {
                let is_break = self.at(TokenKind::Break);
                self.start(if is_break {
                    NodeKind::BreakStmt
                } else {
                    NodeKind::ContinueStmt
                });
                let token = self.bump().unwrap();
                let end = self.finish_statement(token.span.end, &token.text)?;
                let span = token.span.start..end;
                self.complete();
                statements.push(if is_break {
                    Stmt::Break(span)
                } else {
                    Stmt::Continue(span)
                });
                continue;
            }
            if self.at(TokenKind::While) {
                self.start(NodeKind::WhileStmt);
                let start = self.expect(TokenKind::While, "while")?.span.start;
                let condition = self.expr(0, true)?;
                self.depth += 1;
                let body = self.block()?;
                self.depth -= 1;
                self.eat_trivia();
                self.eat(TokenKind::Semicolon);
                self.complete();
                statements.push(Stmt::While {
                    condition,
                    body,
                    span: start..self.last_significant_end,
                });
                continue;
            }
            if self.at(TokenKind::For) {
                statements.push(Stmt::For(self.for_stmt()?));
                continue;
            }
            if self.assignment_ahead() {
                statements.push(Stmt::Assign(self.assign_stmt()?));
                continue;
            }
            if self.index_assignment_ahead() {
                statements.push(Stmt::IndexAssign(self.index_assign_stmt()?));
                continue;
            }
            let checkpoint = self.checkpoint();
            let expression = self.expr(0, false)?;
            let newline_before_semicolon = self.eat_trivia();
            let had_semicolon = self.eat(TokenKind::Semicolon);
            let newline_after_semicolon = self.eat_trivia();
            if self.at(TokenKind::RBrace) {
                let close = self.expect(TokenKind::RBrace, "}")?.clone();
                self.complete();
                return Ok(Block {
                    statements,
                    tail: Some(expression),
                    span: open.span.start..close.span.end,
                });
            }
            if !(had_semicolon || newline_before_semicolon || newline_after_semicolon) {
                let span = self
                    .significant_span()
                    .unwrap_or(expression.span.end..expression.span.end);
                return Err(Error::at("expected semicolon, newline, or }", span));
            }
            self.start_at(checkpoint, NodeKind::EvalStmt);
            self.complete();
            statements.push(Stmt::Eval(Eval {
                span: expression.span.start..self.last_significant_end,
                value: expression,
            }));
        }
    }

    fn expr(&mut self, min_precedence: u8, before_block: bool) -> Result<Expr> {
        if self.depth > 256 {
            return Err(Error::new("expression nesting exceeds 256 levels"));
        }
        self.depth += 1;
        let result = (|| {
            let checkpoint = self.checkpoint();
            let mut left = self.unary(before_block)?;
            // Casts bind more tightly than multiplication, less tightly than negation.
            // Keep "as" available as an identifier outside a cast.
            let mut cast_depth = self.depth;
            while self
                .significant_index(0)
                .is_some_and(|i| self.tokens[i].text == "as")
            {
                let op = match self.significant_kind(1) {
                    Some(TokenKind::F64Ty) => UnaryOp::ToF64,
                    Some(TokenKind::I64Ty) => UnaryOp::ToI64,
                    _ => break,
                };
                if cast_depth > 256 {
                    return Err(Error::new("expression nesting exceeds 256 levels"));
                }
                cast_depth += 1;
                self.start_at(checkpoint, NodeKind::UnaryExpr);
                self.expect_ident()?;
                self.param_type()?;
                left = Expr {
                    span: left.span.start..self.last_significant_end,
                    kind: ExprKind::Unary(op, Box::new(left)),
                };
                self.complete();
            }
            while let Some((op, precedence)) = self.peek_binary() {
                if precedence < min_precedence {
                    break;
                }
                self.start_at(checkpoint, NodeKind::BinaryExpr);
                self.eat_trivia();
                self.bump();
                if op == BinOp::Or {
                    self.bump();
                }
                let right = self.expr(precedence + 1, before_block)?;
                let span = left.span.start..right.span.end;
                left = Expr {
                    kind: ExprKind::Binary(op, Box::new(left), Box::new(right)),
                    span,
                };
                self.complete();
            }
            Ok(left)
        })();
        self.depth -= 1;
        result
    }

    fn peek_binary(&self) -> Option<(BinOp, u8)> {
        let op = match self.significant_kind(0)? {
            TokenKind::AndAnd => BinOp::And,
            // Keep individual pipes in the lexer for zero-argument and nested lambdas.
            TokenKind::Pipe
                if self
                    .tokens
                    .get(self.significant_index(0)? + 1)
                    .is_some_and(|t| t.kind == TokenKind::Pipe) =>
            {
                BinOp::Or
            }
            TokenKind::EqEq => BinOp::Eq,
            TokenKind::BangEq => BinOp::Ne,
            TokenKind::Lt => BinOp::Lt,
            TokenKind::LtEq => BinOp::Le,
            TokenKind::Gt => BinOp::Gt,
            TokenKind::GtEq => BinOp::Ge,
            TokenKind::Plus => BinOp::Add,
            TokenKind::Minus => BinOp::Sub,
            TokenKind::Star => BinOp::Mul,
            TokenKind::Slash => BinOp::Div,
            TokenKind::Percent => BinOp::Rem,
            _ => return None,
        };
        Some((op, op.precedence()))
    }

    fn unary(&mut self, before_block: bool) -> Result<Expr> {
        self.eat_trivia();
        if self.at(TokenKind::Minus) || self.at(TokenKind::Bang) {
            if self.depth > 256 {
                return Err(Error::new("expression nesting exceeds 256 levels"));
            }
            self.start(NodeKind::UnaryExpr);
            let token = self.bump().unwrap();
            let op = if token.kind == TokenKind::Bang {
                UnaryOp::Not
            } else {
                UnaryOp::Neg
            };
            self.depth += 1;
            let value = self.unary(before_block);
            self.depth -= 1;
            let value = value?;
            let span = token.span.start..value.span.end;
            self.complete();
            return Ok(Expr {
                kind: ExprKind::Unary(op, Box::new(value)),
                span,
            });
        }
        self.primary(before_block)
    }

    fn primary(&mut self, before_block: bool) -> Result<Expr> {
        let base_checkpoint = self.checkpoint();
        let mut expr = self.atom(before_block)?;
        let mut depth = self.depth;
        while matches!(
            self.significant_kind(0),
            Some(TokenKind::Question | TokenKind::Dot | TokenKind::LBracket | TokenKind::LParen)
        ) {
            if depth > 256 {
                return Err(Error::new("expression nesting exceeds 256 levels"));
            }
            depth += 1;
            if self.at(TokenKind::LParen) {
                // Preserve a parenthesized expression starting the next statement.
                if self.tokens[self.pos..self.significant_index(0).unwrap()]
                    .iter()
                    .any(|t| t.text.contains(['\n', '\r']))
                {
                    break;
                }
                self.start_at(base_checkpoint, NodeKind::CallExpr);
                let args = self.call_args()?;
                expr = Expr {
                    span: expr.span.start..self.last_significant_end,
                    kind: ExprKind::Invoke(Box::new(expr), args),
                };
                self.complete();
                continue;
            }
            if self.eat(TokenKind::Question) {
                self.start_at(base_checkpoint, NodeKind::TryExpr);
                expr = Expr {
                    span: expr.span.start..self.last_significant_end,
                    kind: ExprKind::Try(Box::new(expr)),
                };
                self.complete();
                continue;
            }
            if self.eat(TokenKind::Dot) {
                let (name, field_span) = self.expect_ident()?;
                let span = expr.span.start..field_span.end;
                // Resolve field calls and receiver sugar after type checking the receiver.
                if self.at(TokenKind::LParen) {
                    self.start_at(base_checkpoint, NodeKind::CallExpr);
                    let mut args = vec![expr];
                    args.extend(self.call_args()?);
                    expr = Expr {
                        span: span.start..self.last_significant_end,
                        kind: ExprKind::Call(name, Vec::new(), args, Some(field_span)),
                    };
                    self.complete();
                    continue;
                }
                self.start_at(base_checkpoint, NodeKind::FieldExpr);
                expr = Expr {
                    kind: ExprKind::Field(Box::new(expr), name, field_span),
                    span,
                };
                self.complete();
                continue;
            }
            self.start_at(base_checkpoint, NodeKind::IndexExpr);
            self.expect(TokenKind::LBracket, "[")?;
            let index = self.expr(0, false)?;
            let start = expr.span.start;
            let kind = if self.eat(TokenKind::DotDot) {
                let end = self.expr(0, false)?;
                ExprKind::Subslice(Box::new(expr), Box::new(index), Box::new(end))
            } else {
                ExprKind::Index(Box::new(expr), Box::new(index))
            };
            let close = self.expect(TokenKind::RBracket, "]")?;
            expr = Expr { kind, span: start..close.span.end };
            self.complete();
        }
        Ok(expr)
    }

    /// A `<` directly after an identifier is a generic argument list only when
    /// the matching `>` continues into a call, a struct literal, or a variant
    /// path. Anything else stays an ordered comparison.
    fn generic_args_ahead(&self) -> bool {
        if self.significant_kind(0) != Some(TokenKind::Ident)
            || self.significant_kind(1) != Some(TokenKind::Lt)
        {
            return false;
        }
        let Some(mut index) = self.significant_index(1) else {
            return false;
        };
        let mut depth = 0usize;
        let mut scanned = 0usize;
        while index < self.tokens.len() && scanned < 64 {
            let token = &self.tokens[index];
            if !token.kind.is_trivia() {
                scanned += 1;
                match token.kind {
                    TokenKind::Lt => depth += 1,
                    TokenKind::Gt => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return self
                                .significant_after(index)
                                .and_then(|next| self.tokens.get(next))
                                .is_some_and(|next| {
                                    matches!(
                                        next.kind,
                                        TokenKind::LParen
                                            | TokenKind::LBrace
                                            | TokenKind::ColonColon
                                    )
                                });
                        }
                    }
                    TokenKind::Ident
                    | TokenKind::I64Ty
                    | TokenKind::F64Ty
                    | TokenKind::Comma
                    | TokenKind::Fn
                    | TokenKind::LParen
                    | TokenKind::RParen
                    | TokenKind::LBracket
                    | TokenKind::RBracket => {}
                    _ => return false,
                }
            }
            index += 1;
        }
        false
    }

    fn struct_literal(&mut self) -> Result<Expr> {
        let checkpoint = self.checkpoint();
        let (name, name_span) = self.expect_ident()?;
        self.struct_body(checkpoint, name, name_span, Vec::new())
    }

    fn struct_body(
        &mut self,
        checkpoint: usize,
        name: String,
        name_span: Range<usize>,
        type_args: Vec<ParamType>,
    ) -> Result<Expr> {
        self.start_at(checkpoint, NodeKind::StructExpr);
        self.expect(TokenKind::LBrace, "{")?;
        let mut fields = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::Field);
            let (field, span) = self.expect_ident()?;
            self.expect(TokenKind::Colon, ":")?;
            let value = self.expr(0, false)?;
            fields.push(FieldInit {
                name: field,
                span,
                value,
            });
            self.complete();
            self.item_separator("fields")?;
        }
        let close = self.expect(TokenKind::RBrace, "}")?;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Struct(name, type_args, fields),
            span: name_span.start..close.span.end,
        })
    }

    fn call_body(
        &mut self,
        checkpoint: usize,
        name: String,
        name_span: Range<usize>,
        type_args: Vec<ParamType>,
    ) -> Result<Expr> {
        self.start_at(checkpoint, NodeKind::CallExpr);
        let args = self.call_args()?;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Call(name, type_args, args, None),
            span: name_span.start..self.last_significant_end,
        })
    }

    fn call_args(&mut self) -> Result<Vec<Expr>> {
        let mut args = Vec::new();
        self.expect(TokenKind::LParen, "(")?;
        if !self.at(TokenKind::RParen) {
            loop {
                args.push(self.expr(0, false)?);
                if self.eat(TokenKind::Comma) {
                    if self.at(TokenKind::RParen) {
                        let span = self.significant_span().unwrap();
                        return Err(Error::at("trailing comma in call", span));
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(TokenKind::RParen, ")")?;
        Ok(args)
    }

    fn variant_body(
        &mut self,
        checkpoint: usize,
        name: String,
        name_span: Range<usize>,
        type_args: Vec<ParamType>,
    ) -> Result<Expr> {
        self.start_at(checkpoint, NodeKind::VariantExpr);
        self.expect(TokenKind::ColonColon, "::")?;
        let (variant, _) = self.expect_ident()?;
        let args = self.payload(|p| p.expr(0, false))?;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Variant(name, type_args, variant, args),
            span: name_span.start..self.last_significant_end,
        })
    }

    fn lambda(&mut self, before_block: bool) -> Result<Expr> {
        self.start(NodeKind::LambdaExpr);
        let start = self.significant_span().unwrap().start;
        let (params, result, body) = if self.eat(TokenKind::Fn) {
            let params = self.parameter_list()?;
            let result = self.param_type()?.0;
            (params, Some(result), self.block()?)
        } else {
            self.expect(TokenKind::Pipe, "|")?;
            let params = self.parameters_until(TokenKind::Pipe, "|")?;
            let tail = self.expr(0, before_block)?;
            let body = Block {
                statements: Vec::new(),
                span: tail.span.clone(),
                tail: Some(tail),
            };
            (params, None, body)
        };
        self.complete();
        Ok(Expr {
            kind: ExprKind::Lambda(params, result, Box::new(body)),
            span: start..self.last_significant_end,
        })
    }

    fn atom(&mut self, before_block: bool) -> Result<Expr> {
        self.eat_trivia();
        match self.significant_kind(0) {
            Some(kind @ (TokenKind::Quoted | TokenKind::Escaped)) => {
                self.start(NodeKind::Literal);
                let token = self.expect(kind, "string")?;
                self.complete();
                Ok(Expr {
                    kind: ExprKind::CStr(string_literal(token)?),
                    span: token.span.clone(),
                })
            }
            Some(kind @ (TokenKind::Int | TokenKind::Float)) => {
                self.start(NodeKind::Literal);
                let token = self.expect(kind, "number")?.clone();
                self.complete();
                Ok(Expr {
                    kind: if kind == TokenKind::Float {
                        ExprKind::Float(token.text)
                    } else {
                        ExprKind::Int(token.text)
                    },
                    span: token.span,
                })
            }
            Some(kind @ (TokenKind::True | TokenKind::False)) => {
                self.start(NodeKind::Literal);
                let token = self.expect(kind, "boolean")?.clone();
                self.complete();
                Ok(Expr {
                    kind: ExprKind::Bool(kind == TokenKind::True),
                    span: token.span,
                })
            }
            Some(TokenKind::Ident) => {
                let checkpoint = self.checkpoint();
                if self.generic_args_ahead() {
                    let (name, name_span) = self.expect_ident()?;
                    let type_args = self.type_args()?;
                    if self.at(TokenKind::ColonColon) {
                        return self.variant_body(checkpoint, name, name_span, type_args);
                    }
                    if self.at(TokenKind::LBrace) {
                        return self.struct_body(checkpoint, name, name_span, type_args);
                    }
                    if self.at(TokenKind::LParen) {
                        return self.call_body(checkpoint, name, name_span, type_args);
                    }
                    let span = self
                        .significant_span()
                        .unwrap_or(name_span.start..name_span.end);
                    return Err(Error::at(
                        "expected call, struct or variant after type arguments",
                        span,
                    ));
                }
                if self.significant_kind(1) == Some(TokenKind::ColonColon) {
                    let (name, span) = self.expect_ident()?;
                    return self.variant_body(checkpoint, name, span, Vec::new());
                }
                // A bare identifier may also end a loop bound or condition.
                if self.significant_kind(1) == Some(TokenKind::LBrace)
                    && (self.significant_kind(3) == Some(TokenKind::Colon)
                        || (!before_block && self.significant_kind(2) == Some(TokenKind::RBrace)))
                {
                    return self.struct_literal();
                }
                if self.significant_kind(1) == Some(TokenKind::LParen) {
                    let (name, name_span) = self.expect_ident()?;
                    return self.call_body(checkpoint, name, name_span, Vec::new());
                }
                self.start(NodeKind::Variable);
                let (name, span) = self.expect_ident()?;
                self.complete();
                Ok(Expr {
                    kind: ExprKind::Var(name),
                    span,
                })
            }
            Some(TokenKind::LParen) => {
                self.start(NodeKind::ParenExpr);
                let open = self.expect(TokenKind::LParen, "(")?.clone();
                let inner = self.expr(0, false)?;
                let close = self.expect(TokenKind::RParen, ")")?.clone();
                self.complete();
                Ok(Expr {
                    kind: inner.kind,
                    span: open.span.start..close.span.end,
                })
            }
            Some(TokenKind::Pipe | TokenKind::Fn) => self.lambda(before_block),
            Some(TokenKind::If) => self.if_expr(),
            Some(TokenKind::Match) => self.match_expr(),
            Some(TokenKind::Perform) => self.perform_expr(),
            Some(TokenKind::Handle) => self.handle_expr(),
            Some(TokenKind::Resume) => self.resume_expr(),
            Some(TokenKind::Unknown) => {
                let span = self.significant_span().unwrap_or(0..0);
                Err(Error::at("unexpected character", span))
            }
            Some(_) => {
                let span = self.significant_span().unwrap_or(0..0);
                Err(Error::at("expected expression", span))
            }
            None => Err(Error::new("expected expression")),
        }
    }

    fn match_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::MatchExpr);
        let start = self.expect(TokenKind::Match, "match")?.span.start;
        let value = self.expr(0, true)?;
        self.expect(TokenKind::LBrace, "{")?;
        let mut arms = Vec::new();
        while !self.at(TokenKind::RBrace) {
            self.eat_trivia();
            self.start(NodeKind::MatchArm);
            let (name, name_span) = self.expect_ident()?;
            let (pattern, bindings) = if name == "_" && !self.at(TokenKind::ColonColon) {
                (None, Vec::new())
            } else {
                self.expect(TokenKind::ColonColon, "::")?;
                let (variant, _) = self.expect_ident()?;
                (Some((name, variant)), self.payload(Self::expect_ident)?)
            };
            let span = name_span.start..self.last_significant_end;
            self.expect(TokenKind::FatArrow, "=>")?;
            let body = if self.at(TokenKind::LBrace) {
                self.block()?
            } else {
                let tail = self.expr(0, false)?;
                Block {
                    statements: Vec::new(),
                    span: tail.span.clone(),
                    tail: Some(tail),
                }
            };
            arms.push(MatchArm {
                pattern,
                bindings,
                span,
                body,
            });
            self.complete();
            self.item_separator("match arms")?;
        }
        let end = self.expect(TokenKind::RBrace, "}")?.span.end;
        self.complete();
        Ok(Expr {
            kind: ExprKind::Match(Box::new(value), arms),
            span: start..end,
        })
    }

    fn if_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::IfExpr);
        let token = self.expect(TokenKind::If, "if")?.clone();
        let condition = self.expr(0, true)?;
        let mut then_block = self.block()?;
        let else_block = if !self.eat(TokenKind::Else) {
            // A one-armed conditional is unit-valued. Keep the tail's effects
            // and source span without manufacturing an editable expression.
            if let Some(value) = then_block.tail.take() {
                then_block.statements.push(Stmt::Eval(Eval {
                    span: value.span.clone(),
                    value,
                }));
            }
            let end = then_block.span.end;
            Block {
                statements: Vec::new(),
                tail: None,
                span: end..end,
            }
        } else if self.at(TokenKind::If) {
            if self.depth > 256 {
                return Err(Error::new("expression nesting exceeds 256 levels"));
            }
            self.depth += 1;
            let nested = self.if_expr()?;
            self.depth -= 1;
            Block {
                statements: Vec::new(),
                span: nested.span.clone(),
                tail: Some(nested),
            }
        } else {
            self.block()?
        };
        let span = token.span.start..else_block.span.end;
        self.complete();
        Ok(Expr {
            kind: ExprKind::If(
                Box::new(condition),
                Box::new(then_block),
                Box::new(else_block),
            ),
            span,
        })
    }
}

/// Parse a standalone replacement expression. Every token, including trivia,
/// must belong to the expression input and no trailing tokens are accepted.
pub fn parse_expression(source: &str) -> Result<Expr> {
    if source.len() > 64 * 1024 {
        return Err(Error::new("replacement expression exceeds 64 KiB limit"));
    }
    let tokens = lex(source);
    let meaningful_tokens = tokens
        .iter()
        .filter(|token| !token.kind.is_trivia())
        .count();
    if meaningful_tokens > 1024 {
        return Err(Error::new(
            "replacement expression exceeds 1024 token limit",
        ));
    }
    let mut parser = Parser::new(&tokens);
    parser.start(NodeKind::Root);
    let expr = parser.expr(0, false)?;
    parser.eat_trivia();
    if !parser.is_eof() {
        let span = parser
            .significant_span()
            .unwrap_or(source.len()..source.len());
        return Err(Error::at("expected exactly one expression", span));
    }
    parser.complete();
    Ok(expr)
}
