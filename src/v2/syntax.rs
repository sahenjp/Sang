use super::error::{Error, Result};
use super::token::{lex, Token, TokenKind};
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub functions: Vec<Function>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub name_span: Range<usize>,
    pub params: Vec<Param>,
    pub return_span: Range<usize>,
    pub body: Block,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub span: Range<usize>,
    pub ty_span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub lets: Vec<Let>,
    pub tail: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Let {
    pub name: String,
    pub name_span: Range<usize>,
    pub value: Expr,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExprKind {
    Int(String),
    Var(String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    If(Box<Expr>, Box<Block>, Box<Block>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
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
            BinOp::Eq | BinOp::Ne => 1,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 2,
            BinOp::Add | BinOp::Sub => 3,
            BinOp::Mul | BinOp::Div | BinOp::Rem => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Root,
    Function,
    ParamList,
    Param,
    Block,
    LetStmt,
    Literal,
    Variable,
    UnaryExpr,
    BinaryExpr,
    CallExpr,
    IfExpr,
    ParenExpr,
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
    if source.len() > 1024 * 1024 {
        return Err(Error::new("input exceeds 1 MiB limit"));
    }
    let tokens = lex(source);
    let meaningful_tokens = tokens
        .iter()
        .filter(|token| !token.kind.is_trivia())
        .count();
    if meaningful_tokens > 1024 {
        return Err(Error::new("input exceeds 1024 token limit"));
    }
    let mut parser = Parser::new(&tokens);
    parser.start(NodeKind::Root);
    let mut functions = Vec::new();
    loop {
        parser.eat_trivia();
        if parser.is_eof() {
            break;
        }
        if parser.at(TokenKind::Fn) {
            functions.push(parser.function()?);
        } else {
            let span = parser
                .significant_span()
                .unwrap_or(source.len()..source.len());
            return Err(Error::at("expected fn declaration", span));
        }
    }
    parser.complete();
    if functions.is_empty() {
        return Err(Error::new("expected at least one function"));
    }
    let separator_adjusted_tokens = functions.iter().fold(meaningful_tokens, |count, function| {
        count.saturating_add(missing_semicolons_in_block(&function.body))
    });
    if separator_adjusted_tokens > 1024 {
        return Err(Error::new("input exceeds 1024 token limit"));
    }
    if parser.pos != tokens.len() {
        let span = tokens
            .get(parser.pos)
            .map(|t| t.span.clone())
            .unwrap_or(source.len()..source.len());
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
        program: Program { functions },
        cst,
    })
}

fn missing_semicolons_in_block(block: &Block) -> usize {
    block
        .lets
        .iter()
        .map(|binding| {
            usize::from(binding.value.span.end == binding.span.end)
                .saturating_add(missing_semicolons_in_expr(&binding.value))
        })
        .sum::<usize>()
        .saturating_add(missing_semicolons_in_expr(&block.tail))
}

fn missing_semicolons_in_expr(expr: &Expr) -> usize {
    match &expr.kind {
        ExprKind::Unary(_, value) => missing_semicolons_in_expr(value),
        ExprKind::Binary(_, left, right) => {
            missing_semicolons_in_expr(left).saturating_add(missing_semicolons_in_expr(right))
        }
        ExprKind::Call(_, args) => args.iter().map(missing_semicolons_in_expr).sum(),
        ExprKind::If(condition, then_block, else_block) => missing_semicolons_in_expr(condition)
            .saturating_add(missing_semicolons_in_block(then_block))
            .saturating_add(missing_semicolons_in_block(else_block)),
        ExprKind::Int(_) | ExprKind::Var(_) => 0,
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
                start = start.min(child.span.start);
                end = end.max(child.span.end);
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

    fn function(&mut self) -> Result<Function> {
        self.start(NodeKind::Function);
        let fn_token = self.expect(TokenKind::Fn, "fn")?.clone();
        let (name, name_span) = self.expect_ident()?;
        self.expect(TokenKind::LParen, "(")?;
        self.start(NodeKind::ParamList);
        let mut params = Vec::new();
        if !self.at(TokenKind::RParen) {
            loop {
                self.start(NodeKind::Param);
                let (first_name, first_span) = self.expect_ident()?;
                let mut names = vec![(first_name, first_span)];
                while self.at(TokenKind::Comma) {
                    self.eat(TokenKind::Comma);
                    names.push(self.expect_ident()?);
                }
                let type_token = self.expect(TokenKind::I64Ty, "i64 parameter type")?.clone();
                for (param_name, param_span) in names {
                    params.push(Param {
                        name: param_name,
                        span: param_span,
                        ty_span: type_token.span.clone(),
                    });
                }
                self.complete();
                if !self.eat(TokenKind::Comma) {
                    break;
                }
                if self.at(TokenKind::RParen) {
                    let span = self.significant_span().unwrap_or(type_token.span.clone());
                    return Err(Error::at("trailing comma in parameter list", span));
                }
            }
        }
        self.complete();
        self.expect(TokenKind::RParen, ")")?;
        let return_token = self.expect(TokenKind::I64Ty, "i64 return type")?.clone();
        let body = self.block()?;
        let end = body.span.end;
        self.complete();
        Ok(Function {
            name,
            name_span,
            params,
            return_span: return_token.span,
            body,
            span: fn_token.span.start..end,
        })
    }

    fn block(&mut self) -> Result<Block> {
        self.start(NodeKind::Block);
        let open = self.expect(TokenKind::LBrace, "{")?.clone();
        let mut lets = Vec::new();
        loop {
            self.eat_trivia();
            if self.at(TokenKind::RBrace) {
                let span = self
                    .significant_span()
                    .unwrap_or(open.span.end..open.span.end);
                return Err(Error::at("expected an expression in block", span));
            }
            if self.at(TokenKind::Let) {
                self.start(NodeKind::LetStmt);
                let let_token = self.expect(TokenKind::Let, "let")?.clone();
                let (name, name_span) = self.expect_ident()?;
                self.expect(TokenKind::Eq, "=")?;
                let value = self.expr(0)?;
                let newline = self.eat_trivia();
                let had_semicolon = self.eat(TokenKind::Semicolon);
                if !had_semicolon && !newline && !self.at(TokenKind::RBrace) {
                    let span = self
                        .significant_span()
                        .unwrap_or(value.span.end..value.span.end);
                    return Err(Error::at("expected semicolon or newline after let", span));
                }
                let end = self.last_significant_end;
                self.complete();
                lets.push(Let {
                    name,
                    name_span,
                    value,
                    span: let_token.span.start..end,
                });
                continue;
            }
            let tail = self.expr(0)?;
            self.eat_trivia();
            self.eat(TokenKind::Semicolon);
            self.eat_trivia();
            let close = self.expect(TokenKind::RBrace, "}")?.clone();
            self.complete();
            return Ok(Block {
                lets,
                tail,
                span: open.span.start..close.span.end,
            });
        }
    }

    fn expr(&mut self, min_precedence: u8) -> Result<Expr> {
        if self.depth > 256 {
            return Err(Error::new("expression nesting exceeds 256 levels"));
        }
        self.depth += 1;
        let result = (|| {
            let checkpoint = self.checkpoint();
            let mut left = self.unary()?;
            loop {
                let Some((op, precedence)) = self.peek_binary() else {
                    break;
                };
                if precedence < min_precedence {
                    break;
                }
                self.start_at(checkpoint, NodeKind::BinaryExpr);
                self.eat_trivia();
                self.bump();
                let right = self.expr(precedence + 1)?;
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

    fn unary(&mut self) -> Result<Expr> {
        self.eat_trivia();
        if self.at(TokenKind::Minus) {
            if self.depth > 256 {
                return Err(Error::new("expression nesting exceeds 256 levels"));
            }
            self.start(NodeKind::UnaryExpr);
            let token = self.expect(TokenKind::Minus, "-")?.clone();
            self.depth += 1;
            let value = self.unary();
            self.depth -= 1;
            let value = value?;
            let span = token.span.start..value.span.end;
            self.complete();
            return Ok(Expr {
                kind: ExprKind::Unary(UnaryOp::Neg, Box::new(value)),
                span,
            });
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr> {
        self.eat_trivia();
        match self.significant_kind(0) {
            Some(TokenKind::Int) => {
                self.start(NodeKind::Literal);
                let token = self.expect(TokenKind::Int, "integer")?.clone();
                self.complete();
                Ok(Expr {
                    kind: ExprKind::Int(token.text),
                    span: token.span,
                })
            }
            Some(TokenKind::Ident) => {
                if self.significant_kind(1) == Some(TokenKind::LParen) {
                    self.start(NodeKind::CallExpr);
                    let name = self.expect_ident()?;
                    self.expect(TokenKind::LParen, "(")?;
                    let mut args = Vec::new();
                    if !self.at(TokenKind::RParen) {
                        loop {
                            args.push(self.expr(0)?);
                            if self.eat(TokenKind::Comma) {
                                if self.at(TokenKind::RParen) {
                                    let span = self.significant_span().unwrap_or(
                                        args.last()
                                            .map(|e| e.span.clone())
                                            .unwrap_or(name.1.clone()),
                                    );
                                    return Err(Error::at("trailing comma in call", span));
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    let close = self.expect(TokenKind::RParen, ")")?.clone();
                    let span = name.1.start..close.span.end;
                    self.complete();
                    Ok(Expr {
                        kind: ExprKind::Call(name.0, args),
                        span,
                    })
                } else {
                    self.start(NodeKind::Variable);
                    let (name, span) = self.expect_ident()?;
                    self.complete();
                    Ok(Expr {
                        kind: ExprKind::Var(name),
                        span,
                    })
                }
            }
            Some(TokenKind::LParen) => {
                self.start(NodeKind::ParenExpr);
                let open = self.expect(TokenKind::LParen, "(")?.clone();
                let inner = self.expr(0)?;
                let close = self.expect(TokenKind::RParen, ")")?.clone();
                self.complete();
                Ok(Expr {
                    kind: inner.kind,
                    span: open.span.start..close.span.end,
                })
            }
            Some(TokenKind::If) => self.if_expr(),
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

    fn if_expr(&mut self) -> Result<Expr> {
        self.start(NodeKind::IfExpr);
        let token = self.expect(TokenKind::If, "if")?.clone();
        let condition = self.expr(0)?;
        let then_block = self.block()?;
        self.expect(TokenKind::Else, "else")?;
        let else_block = self.block()?;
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
    let expr = parser.expr(0)?;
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
