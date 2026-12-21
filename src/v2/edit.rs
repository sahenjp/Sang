use super::error::{Error, Result};
use super::hir::{HirBlock, HirExpr, HirExprKind, HirProgram, HirStmt, Type};
use super::json::{self, Json};
use super::syntax::{
    parse, parse_expression, BinOp, Cst, CstElement, Expr, ExprKind, NodeKind, UnaryOp,
};
use super::token::{lex, TokenKind};
use std::collections::HashSet;
use std::ops::Range;

pub fn revision(source: &str) -> String {
    project_revision([source])
}

pub(super) fn project_revision<'a>(sources: impl IntoIterator<Item = &'a str>) -> String {
    // FNV-1a, used as a deterministic optimistic-concurrency token rather
    // than as a cryptographic hash.
    let mut hash = 0xcbf29ce484222325u64;
    // DFS import order is deterministic. 0xff cannot occur in UTF-8, so
    // file boundaries are unambiguous and single-file revisions stay stable.
    for (index, source) in sources.into_iter().enumerate() {
        let separator = (index != 0).then_some(0xff);
        for byte in separator.into_iter().chain(source.bytes()) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}")
}

pub struct ExprInfo {
    pub qualified_id: String,
    pub local_id: String,
    pub ty: Type,
    pub kind: &'static str,
    pub span: std::ops::Range<usize>,
    pub text: String,
}

fn kind(expr: &HirExpr) -> &'static str {
    match &expr.kind {
        HirExprKind::Struct(_) => "struct",
        HirExprKind::Variant(..) => "variant",
        HirExprKind::Match(..) => "match",
        HirExprKind::Try { .. } => "try",
        HirExprKind::Field(..) => "field",
        HirExprKind::Int(_) => "int",
        HirExprKind::Float(_) => "float",
        HirExprKind::Bool(_) => "bool",
        HirExprKind::CStr(_) => "cstr",
        HirExprKind::Var(_) => "variable",
        HirExprKind::Unary(_, _) => "unary",
        HirExprKind::Binary(_, _, _) => "binary",
        HirExprKind::FuncAddr(_) => "function",
        HirExprKind::CallIndirect(..) | HirExprKind::Call(_, _) => "call",
        HirExprKind::If(_, _, _) => "if",
        HirExprKind::Index(_, _) => "index",
        HirExprKind::Subslice(..) => "subslice",
        HirExprKind::BytesOf(_) => "bytes_of",
        HirExprKind::Buffer(..) if expr.ty == Type::Buffer(super::syntax::Elem::U8) => "bytes",
        HirExprKind::Len(_) => "len",
        HirExprKind::Buffer(_, _) => "buffer",
        HirExprKind::Arg(_) => "arg",
        HirExprKind::ReadByte => "read_byte",
        HirExprKind::WriteByte(_) => "write_byte",
        HirExprKind::Perform(..) => "perform",
        HirExprKind::Handle(_) => "handle",
        HirExprKind::Resume { .. } => "resume",
        HirExprKind::FrameLoad(_) => "frame",
    }
}

/// Compound assignments lower to a binary expression with a synthetic target
/// read. Only its right operand has an editable source expression.
fn assignment_rhs(value: &HirExpr, compound: bool) -> &HirExpr {
    if compound {
        let HirExprKind::Binary(_, _, rhs) = &value.kind else {
            unreachable!("compound assignments lower to a binary expression")
        };
        rhs
    } else {
        value
    }
}

fn collect_block(function: &str, block: &HirBlock, source: &str, out: &mut Vec<ExprInfo>) {
    for statement in &block.statements {
        match statement {
            HirStmt::Let(binding) => collect_expr(function, &binding.value, source, out),
            HirStmt::Assign(assign) => collect_expr(
                function,
                assignment_rhs(&assign.value, assign.compound),
                source,
                out,
            ),
            HirStmt::IndexAssign(assign) => {
                collect_expr(function, &assign.index, source, out);
                collect_expr(function, &assign.value, source, out);
            }
            HirStmt::While(condition, body) => {
                collect_expr(function, condition, source, out);
                collect_block(function, body, source, out);
            }
            HirStmt::For(loop_stmt) => {
                collect_expr(function, &loop_stmt.start, source, out);
                collect_expr(function, &loop_stmt.end, source, out);
                collect_block(function, &loop_stmt.body, source, out);
            }
            HirStmt::Break(_) | HirStmt::Continue(_) => {}
            HirStmt::Eval(value) => collect_expr(function, value, source, out),
            HirStmt::FrameStore {
                value, compound, ..
            } => collect_expr(function, assignment_rhs(value, *compound), source, out),
        }
    }
    if let Some(tail) = &block.tail {
        collect_expr(function, tail, source, out);
    }
}

fn expression_text(source: &str, span: Range<usize>) -> String {
    source
        .get(span)
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn collect_expr(function: &str, expr: &HirExpr, source: &str, out: &mut Vec<ExprInfo>) {
    let text = if source.is_empty() {
        String::new()
    } else {
        expression_text(source, expr.span.clone())
    };
    out.push(ExprInfo {
        qualified_id: format!("{function}:{}", expr.id),
        local_id: expr.id.clone(),
        ty: expr.ty,
        kind: kind(expr),
        span: expr.span.clone(),
        text,
    });
    match &expr.kind {
        HirExprKind::Match(value, arms) => {
            collect_expr(function, value, source, out);
            for arm in arms {
                collect_block(function, &arm.body, source, out);
            }
        }
        HirExprKind::Struct(fields) | HirExprKind::Variant(_, fields) => {
            for (_, value) in fields {
                collect_expr(function, value, source, out);
            }
        }
        HirExprKind::Try { value, .. }
        | HirExprKind::Field(value, _)
        | HirExprKind::Unary(_, value) => collect_expr(function, value, source, out),
        HirExprKind::Binary(_, left, right) => {
            collect_expr(function, left, source, out);
            collect_expr(function, right, source, out);
        }
        HirExprKind::Call(_, args) | HirExprKind::CallIndirect(_, args) => {
            if let HirExprKind::CallIndirect(callee, _) = &expr.kind {
                collect_expr(function, callee, source, out);
            }
            for arg in args {
                collect_expr(function, arg, source, out);
            }
        }
        HirExprKind::If(condition, then_block, else_block) => {
            collect_expr(function, condition, source, out);
            collect_block(function, then_block, source, out);
            collect_block(function, else_block, source, out);
        }
        HirExprKind::Subslice(base, start, end) => {
            for value in [base, start, end] {
                collect_expr(function, value, source, out);
            }
        }
        HirExprKind::Index(base, index) => {
            collect_expr(function, base, source, out);
            collect_expr(function, index, source, out);
        }
        HirExprKind::BytesOf(value) | HirExprKind::Len(value) | HirExprKind::Arg(value) | HirExprKind::WriteByte(value) => {
            collect_expr(function, value, source, out)
        }
        HirExprKind::Buffer(len, fill) => {
            collect_expr(function, len, source, out);
            collect_expr(function, fill, source, out);
        }
        HirExprKind::Perform(_, _, args) => {
            for arg in args {
                collect_expr(function, arg, source, out);
            }
        }
        HirExprKind::Handle(handle) => collect_block(function, &handle.body, source, out),
        HirExprKind::Resume { value, .. } => collect_expr(function, value, source, out),
        HirExprKind::ReadByte
        | HirExprKind::FrameLoad(_)
        | HirExprKind::Int(_)
        | HirExprKind::Float(_)
        | HirExprKind::Bool(_)
        | HirExprKind::CStr(_)
        | HirExprKind::FuncAddr(_)
        | HirExprKind::Var(_) => {}
    }
}

pub fn expressions(program: &HirProgram, source: &str) -> Vec<ExprInfo> {
    let mut out = Vec::new();
    for function in &program.functions {
        collect_block(&function.name, &function.body, source, &mut out);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetKind {
    Expression(OperandContext),
    Item(&'static str),
    Body,
}

#[derive(Clone)]
struct Target {
    span: Range<usize>,
    kind: TargetKind,
}

/// Only the entry CST is editable. In particular, generic declarations appear
/// once here even when the HIR has zero or many specializations.
fn declarations(cst: &Cst) -> Vec<(String, Target)> {
    let mut targets = Vec::new();
    for child in &cst.root.children {
        let CstElement::Node(node) = child else {
            continue;
        };
        let kind = match node.kind {
            NodeKind::Function => "fn",
            NodeKind::StructDef => "struct",
            NodeKind::EnumDef => "enum",
            _ => continue,
        };
        let tokens = node.children.iter().filter_map(|child| match child {
            CstElement::Token(i) => Some(&cst.tokens[*i]),
            _ => None,
        });
        // Skip the optional extern "C" prefix and trivia around the keyword.
        let Some(name) = tokens
            .skip_while(|t| !matches!(t.kind, TokenKind::Fn | TokenKind::Struct | TokenKind::Enum))
            .find(|t| t.kind == TokenKind::Ident)
        else {
            continue;
        };
        targets.push((
            name.text.clone(),
            Target {
                kind: TargetKind::Item(kind),
                span: node.span.clone(),
            },
        ));
        if let Some(block) = node.children.iter().find_map(|child| match child {
            CstElement::Node(block) if block.kind == NodeKind::Block => Some(block),
            _ => None,
        }) {
            // The block CST also owns any trivia before its opening brace.
            if let Some(open) = block.children.iter().find_map(|child| match child {
                CstElement::Token(i) if cst.tokens[*i].kind == TokenKind::LBrace => {
                    Some(&cst.tokens[*i])
                }
                _ => None,
            }) {
                targets.push((
                    format!("{}:body", name.text),
                    Target {
                        kind: TargetKind::Body,
                        span: open.span.start..block.span.end,
                    },
                ));
            }
        }
    }
    targets
}

fn resolve(program: &HirProgram, items: &[(String, Target)], id: &str) -> Result<Target> {
    if id.contains(':') && !id.ends_with(":body") {
        let target = find_expression(program, id)?;
        return Ok(Target {
            span: target.expr.span.clone(),
            kind: TargetKind::Expression(target.context),
        });
    }
    let mut matches = items.iter().filter(|(name, _)| name == id);
    let (_, target) = matches
        .next()
        .ok_or_else(|| Error::new(format!("unknown entry item or body: {id}")))?;
    if matches.next().is_some() {
        return Err(Error::new(format!("ambiguous item id: {id}")));
    }
    Ok(target.clone())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum InspectFormat {
    Text,
    Json,
    Brief,
}

pub fn inspect(program: &HirProgram, source: &str, cst: &Cst) -> String {
    inspect_with_revision(
        program,
        source,
        cst,
        &revision(source),
        None,
        InspectFormat::Text,
    )
    .expect("an unfiltered inspection always has a selection")
}

pub(super) fn inspect_with_revision(
    program: &HirProgram,
    source: &str,
    cst: &Cst,
    rev: &str,
    function: Option<&str>,
    format: InspectFormat,
) -> Result<String> {
    use std::fmt::Write;
    let items = declarations(cst);
    let selection = if let Some(function) = function {
        if function.is_empty() || function.chars().any(char::is_whitespace) {
            return Err(Error::new("malformed function name for --fn"));
        }
        let (_, target) = items
            .iter()
            .find(|(id, target)| id == function && matches!(target.kind, TargetKind::Item("fn")))
            .ok_or_else(|| Error::new(format!("unknown function: {function}")))?;
        target.span.clone()
    } else {
        0..source.len()
    };
    let selected = |s: &Range<usize>| selection.start <= s.start && s.end <= selection.end;
    let text = format == InspectFormat::Text;
    let mut out = if text {
        format!("revision: {rev}\n")
    } else {
        format!(
            r#"{{"ok":true,"revision":"{rev}","span":[{},{}],"source":"{}","items":["#,
            selection.start,
            selection.end,
            json::escape(&source[selection.clone()])
        )
    };
    let mut comma = "";
    for (id, target) in items {
        if !selected(&target.span) {
            continue;
        }
        let span = target.span;
        let kind = match target.kind {
            TargetKind::Item(kind) => kind,
            TargetKind::Body => "body",
            TargetKind::Expression(_) => unreachable!(),
        };
        if text {
            let label = if kind == "body" {
                format!("body {id}")
            } else {
                format!("item {id} kind={kind}")
            };
            writeln!(out, "{label} span={}..{}", span.start, span.end).unwrap();
        } else {
            write!(
                out,
                r#"{comma}["{}","{kind}",{},{}]"#,
                json::escape(&id),
                span.start,
                span.end
            )
            .unwrap();
            comma = ",";
        }
    }
    if !text {
        if format == InspectFormat::Brief {
            out.push_str("]}\n");
            return Ok(out);
        }
        out.push_str("],\"expressions\":[");
    }
    comma = "";
    // HIR names may belong to a specialization or lifted closure. Select by
    // source span. The full legacy listing includes compiler-generated nodes.
    // Don't materialize overlapping source snippets for a structured query.
    for expr in expressions(program, "") {
        if !selected(&expr.span) || (expr.span.is_empty() && (!text || function.is_some())) {
            continue;
        }
        let ty = program.structs.type_name(expr.ty);
        if text {
            let snippet = expression_text(source, expr.span.clone());
            writeln!(
                out,
                "expr {} type={ty} kind={} span={}..{} text={snippet}",
                expr.qualified_id, expr.kind, expr.span.start, expr.span.end
            )
            .unwrap();
        } else {
            write!(
                out,
                r#"{comma}["{}","{}","{}",{},{}]"#,
                json::escape(&expr.qualified_id),
                json::escape(&ty),
                expr.kind,
                expr.span.start,
                expr.span.end
            )
            .unwrap();
            comma = ",";
        }
    }
    if !text {
        out.push_str("]}\n");
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OperandContext {
    None,
    Unary,
    BinaryLeft(BinOp),
    BinaryRight(BinOp),
}

struct TargetExpr<'a> {
    expr: &'a HirExpr,
    context: OperandContext,
}

fn find_expression<'a>(program: &'a HirProgram, qualified: &str) -> Result<TargetExpr<'a>> {
    let Some((function_name, local)) = qualified.split_once(':') else {
        return Err(Error::new(
            "malformed expression id; expected FUNCTION:PATH",
        ));
    };
    if function_name.is_empty() || local.is_empty() || local.chars().any(char::is_whitespace) {
        return Err(Error::new("malformed expression id"));
    }
    let function = program
        .functions
        .iter()
        .find(|function| function.name == function_name)
        .ok_or_else(|| Error::new(format!("unknown function in id: {function_name}")))?;

    fn block_expr<'a>(block: &'a HirBlock, local: &str) -> Option<TargetExpr<'a>> {
        for statement in &block.statements {
            let found = match statement {
                HirStmt::Let(binding) => find_in_expr(&binding.value, local, OperandContext::None),
                HirStmt::Assign(assign) => find_in_expr(
                    assignment_rhs(&assign.value, assign.compound),
                    local,
                    OperandContext::None,
                ),
                HirStmt::IndexAssign(assign) => {
                    find_in_expr(&assign.index, local, OperandContext::None)
                        .or_else(|| find_in_expr(&assign.value, local, OperandContext::None))
                }
                HirStmt::While(condition, body) => {
                    find_in_expr(condition, local, OperandContext::None)
                        .or_else(|| block_expr(body, local))
                }
                HirStmt::For(loop_stmt) => {
                    find_in_expr(&loop_stmt.start, local, OperandContext::None)
                        .or_else(|| find_in_expr(&loop_stmt.end, local, OperandContext::None))
                        .or_else(|| block_expr(&loop_stmt.body, local))
                }
                HirStmt::Break(_) | HirStmt::Continue(_) => None,
                HirStmt::Eval(value) => find_in_expr(value, local, OperandContext::None),
                HirStmt::FrameStore {
                    value, compound, ..
                } => find_in_expr(
                    assignment_rhs(value, *compound),
                    local,
                    OperandContext::None,
                ),
            };
            if found.is_some() {
                return found;
            }
        }
        block
            .tail
            .as_ref()
            .and_then(|tail| find_in_expr(tail, local, OperandContext::None))
    }

    fn find_in_expr<'a>(
        expr: &'a HirExpr,
        local: &str,
        context: OperandContext,
    ) -> Option<TargetExpr<'a>> {
        if expr.id == local {
            return Some(TargetExpr { expr, context });
        }
        match &expr.kind {
            HirExprKind::Match(value, arms) => find_in_expr(value, local, OperandContext::None)
                .or_else(|| arms.iter().find_map(|arm| block_expr(&arm.body, local))),
            HirExprKind::Struct(fields) | HirExprKind::Variant(_, fields) => fields
                .iter()
                .find_map(|(_, value)| find_in_expr(value, local, OperandContext::None)),
            HirExprKind::Field(base, _) => find_in_expr(base, local, OperandContext::None),
            HirExprKind::Try { value, .. } => find_in_expr(value, local, OperandContext::Unary),
            HirExprKind::Unary(_, value) => find_in_expr(value, local, OperandContext::Unary),
            HirExprKind::Binary(op, left, right) => {
                let (left_ctx, right_ctx) =
                    if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                        (OperandContext::None, OperandContext::None)
                    } else {
                        (
                            OperandContext::BinaryLeft(*op),
                            OperandContext::BinaryRight(*op),
                        )
                    };
                find_in_expr(left, local, left_ctx)
                    .or_else(|| find_in_expr(right, local, right_ctx))
            }
            HirExprKind::CallIndirect(callee, args) => {
                find_in_expr(callee, local, OperandContext::Unary).or_else(|| {
                    args.iter()
                        .find_map(|arg| find_in_expr(arg, local, OperandContext::None))
                })
            }
            HirExprKind::Call(_, args) => args
                .iter()
                .find_map(|arg| find_in_expr(arg, local, OperandContext::None)),
            HirExprKind::If(condition, then_block, else_block) => {
                find_in_expr(condition, local, OperandContext::None)
                    .or_else(|| block_expr(then_block, local))
                    .or_else(|| block_expr(else_block, local))
            }
            HirExprKind::Subslice(base, start, end) => [base, start, end].into_iter()
                .find_map(|value| find_in_expr(value, local, OperandContext::None)),
            HirExprKind::Index(base, index) => find_in_expr(base, local, OperandContext::None)
                .or_else(|| find_in_expr(index, local, OperandContext::None)),
            HirExprKind::BytesOf(value) | HirExprKind::Len(value) | HirExprKind::Arg(value) | HirExprKind::WriteByte(value) => {
                find_in_expr(value, local, OperandContext::None)
            }
            HirExprKind::Buffer(len, fill) => find_in_expr(len, local, OperandContext::None)
                .or_else(|| find_in_expr(fill, local, OperandContext::None)),
            HirExprKind::Perform(_, _, args) => args
                .iter()
                .find_map(|arg| find_in_expr(arg, local, OperandContext::None)),
            HirExprKind::Handle(handle) => block_expr(&handle.body, local),
            HirExprKind::Resume { value, .. } => find_in_expr(value, local, OperandContext::None),
            HirExprKind::ReadByte
            | HirExprKind::FrameLoad(_)
            | HirExprKind::Int(_)
            | HirExprKind::Float(_)
            | HirExprKind::Bool(_)
            | HirExprKind::CStr(_)
            | HirExprKind::FuncAddr(_)
            | HirExprKind::Var(_) => None,
        }
    }

    block_expr(&function.body, local)
        .ok_or_else(|| Error::new(format!("unknown expression id {qualified}")))
}

fn is_fully_parenthesized(source: &str) -> bool {
    let tokens: Vec<_> = lex(source)
        .into_iter()
        .filter(|token| !token.kind.is_trivia())
        .collect();
    if tokens.len() < 2
        || tokens.first().map(|token| token.kind) != Some(TokenKind::LParen)
        || tokens.last().map(|token| token.kind) != Some(TokenKind::RParen)
    {
        return false;
    }
    let mut depth = 0usize;
    for (index, token) in tokens.iter().enumerate() {
        match token.kind {
            TokenKind::LParen => depth += 1,
            TokenKind::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 && index + 1 != tokens.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

fn replacement_needs_parentheses(
    replacement: &Expr,
    replacement_text: &str,
    context: OperandContext,
) -> bool {
    if is_fully_parenthesized(replacement_text) {
        return false;
    }
    if matches!(
        replacement.kind,
        ExprKind::Unary(UnaryOp::ToF64 | UnaryOp::ToI64, _)
    ) {
        return context == OperandContext::Unary;
    }
    if matches!(replacement.kind, ExprKind::Lambda(_, None, _)) {
        return context != OperandContext::None;
    }
    let ExprKind::Binary(op, _, _) = &replacement.kind else {
        return false;
    };
    match context {
        OperandContext::None => false,
        OperandContext::Unary => true,
        OperandContext::BinaryLeft(parent) => op.precedence() < parent.precedence(),
        OperandContext::BinaryRight(parent) => op.precedence() <= parent.precedence(),
    }
}

fn word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn word_merge(left: Option<u8>, right: Option<u8>) -> bool {
    left.is_some_and(word_byte) && right.is_some_and(word_byte)
}

/// Return a validated in-memory preview. The file itself is deliberately not
/// modified; callers can review or write the printed candidate themselves.
pub fn patch_preview(
    source: &str,
    qualified_id: &str,
    expected_revision: &str,
    replacement: &str,
    program: &HirProgram,
    validate: impl FnOnce(&str) -> Result<()>,
) -> Result<String> {
    let request = BatchEdit {
        id: qualified_id.into(),
        rev: expected_revision.into(),
        expr: replacement.into(),
    };
    let prepared = prepare_edits(
        source,
        &revision(source),
        &[request],
        program,
        &parse(source)?.cst,
    )
    .map_err(|errors| errors.into_iter().next().unwrap().into_error())?;
    prepared.verify_structure()?;
    validate(&prepared.source)?;
    let updated = super::hir::lower(&parse(&prepared.source)?.program)?;
    prepared.verify(program, &updated)?;
    Ok(prepared.source)
}

/// Replace the expression at `span` with `replacement`, returning the new source
/// and the span the replacement occupies in it.
fn splice(
    source: &str,
    span: Range<usize>,
    context: OperandContext,
    replacement: &str,
) -> Result<(String, Range<usize>)> {
    let replacement = replacement.trim();
    if replacement.is_empty() {
        return Err(Error::new("replacement expression is empty"));
    }
    let replacement_expr = parse_expression(replacement).map_err(|mut error| {
        error.span = None;
        error
    })?;
    let tokens = lex(replacement);
    if tokens.iter().any(|token| token.kind == TokenKind::Comment) {
        return Err(Error::new(
            "replacement expression must not contain comments",
        ));
    }

    let mut insertion = replacement.to_owned();
    if replacement_needs_parentheses(&replacement_expr, replacement, context) {
        insertion = format!("({insertion})");
    } else {
        let before = source.as_bytes()[..span.start].last().copied();
        let after = source.as_bytes()[span.end..].first().copied();
        if word_merge(before, insertion.as_bytes().first().copied()) {
            insertion.insert(0, ' ');
        }
        if word_merge(insertion.as_bytes().last().copied(), after) {
            insertion.push(' ');
        }
    }

    let before = &source[..span.start];
    let after = &source[span.end..];
    // The parser looks across newlines for binary minus and calls. Seal only
    // ambiguous boundaries, placing separators before any trailing comment.
    let mut candidate = before.to_owned();
    let inserted = insertion.trim();
    if inserted.starts_with(['-', '(']) {
        if let Some(prev) = lex(before).into_iter().rev().find(|t| !t.kind.is_trivia()) {
            let joins = prev.kind == TokenKind::Ident
                || (inserted.starts_with('-')
                    && matches!(
                        prev.kind,
                        TokenKind::Int
                            | TokenKind::Float
                            | TokenKind::F64Ty
                            | TokenKind::I64Ty
                            | TokenKind::RParen
                            | TokenKind::RBracket
                            | TokenKind::RBrace
                    ));
            if joins && before[prev.span.end..].contains(['\n', '\r']) {
                candidate.insert(prev.span.end, ';');
            }
        }
    }
    let start = candidate.len() + insertion.len() - insertion.trim_start().len();
    let expected = start..start + inserted.len();
    candidate.push_str(&insertion);
    if !inserted.ends_with(')')
        && tokens.last().is_some_and(|t| t.kind == TokenKind::Ident)
        && lex(after)
            .iter()
            .find(|t| !t.kind.is_trivia())
            .is_some_and(|t| t.kind == TokenKind::LParen)
    {
        candidate.push(';');
    }
    candidate.push_str(after);
    Ok((candidate, expected))
}

/// One `(id, rev, expr)` edit in a `--batch` request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchEdit {
    pub id: String,
    pub rev: String,
    pub expr: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchDiagnostic {
    pub id: Option<String>,
    pub message: String,
    pub span: Option<Range<usize>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedEdit {
    pub id: String,
    pub expr: String,
    pub span: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchApplied {
    pub source: String,
    pub patched_revision: String,
    pub edits: Vec<AppliedEdit>,
}

/// Outcome of a batch patch transaction. On success `applied` carries the
/// patched source; on any failure `diagnostics` lists every problem and nothing
/// is applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchReport {
    pub ok: bool,
    pub revision: String,
    pub diagnostics: Vec<BatchDiagnostic>,
    pub applied: Option<BatchApplied>,
}

/// Parse a batch request document: a JSON array of `{"id", "rev", "expr"}`
/// objects, or an object with an `"edits"` array of them.
pub fn parse_batch(text: &str) -> std::result::Result<Vec<BatchEdit>, String> {
    let value = json::parse(text)?;
    let items: &[Json] = match &value {
        Json::Arr(items) => items,
        Json::Obj(_) => value.get("edits").and_then(Json::as_array).ok_or_else(|| {
            "batch must be a JSON array of {\"id\", \"rev\", \"expr\"} objects \
                 or an object with an \"edits\" array"
                .to_owned()
        })?,
        _ => {
            return Err(
                "batch must be a JSON array of {\"id\", \"rev\", \"expr\"} objects".to_owned(),
            )
        }
    };
    let mut edits = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let field = |name: &str| -> std::result::Result<String, String> {
            item.get(name)
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("edit {index} needs a string \"{name}\""))
        };
        edits.push(BatchEdit {
            id: field("id")?,
            rev: field("rev")?,
            expr: field("expr")?,
        });
    }
    Ok(edits)
}

/// Apply every edit against the original source in one transaction: all
/// revisions must match, all ids must resolve to distinct non-overlapping
/// targets, and the combined result must pass `validate` plus a structural
/// check before anything is reported as applied.
pub fn patch_batch(
    source: &str,
    requests_text: &str,
    program: &HirProgram,
    validate: impl FnOnce(&str) -> Result<HirProgram>,
) -> BatchReport {
    let current_revision = revision(source);
    let fail = |diagnostics: Vec<BatchDiagnostic>| BatchReport {
        ok: false,
        revision: current_revision.clone(),
        diagnostics,
        applied: None,
    };
    let requests = match parse_batch(requests_text) {
        Ok(requests) => requests,
        Err(message) => {
            return fail(vec![BatchDiagnostic {
                id: None,
                message,
                span: None,
            }])
        }
    };
    let error = |e: Error| fail(vec![e.into()]);
    let parsed = match parse(source) {
        Ok(parsed) => parsed,
        Err(e) => return error(e),
    };
    let prepared = match prepare_edits(source, &current_revision, &requests, program, &parsed.cst) {
        Ok(prepared) => prepared,
        Err(errors) => return fail(errors),
    };
    if let Err(e) = prepared
        .verify_structure()
        .and_then(|_| validate(&prepared.source))
        .and_then(|updated| prepared.verify(program, &updated))
    {
        return error(e);
    }
    let patched_revision = revision(&prepared.source);
    prepared.report(current_revision, patched_revision)
}

impl From<Error> for BatchDiagnostic {
    fn from(error: Error) -> Self {
        Self {
            id: None,
            message: error.message,
            span: error.span,
        }
    }
}

impl BatchDiagnostic {
    pub(super) fn into_error(self) -> Error {
        Error {
            message: self.message,
            span: self.span,
        }
    }
}

pub(super) struct Prepared {
    pub source: String,
    edits: Vec<AppliedEdit>,
    targets: Vec<Target>,
}

pub(super) fn prepare_edits(
    source: &str,
    current_revision: &str,
    requests: &[BatchEdit],
    program: &HirProgram,
    cst: &Cst,
) -> std::result::Result<Prepared, Vec<BatchDiagnostic>> {
    let mut diagnostics = Vec::new();
    for request in requests {
        if request.rev != current_revision {
            diagnostics.push(BatchDiagnostic {
                id: Some(request.id.clone()),
                message: format!(
                    "stale revision: expected {}, current {current_revision}",
                    request.rev
                ),
                span: None,
            });
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    let items = declarations(cst);
    let mut resolved: Vec<(&BatchEdit, Target)> = Vec::new();
    let mut seen = HashSet::new();
    for request in requests {
        if !seen.insert(request.id.clone()) {
            diagnostics.push(BatchDiagnostic {
                id: Some(request.id.clone()),
                message: "duplicate edit id in batch".to_owned(),
                span: None,
            });
            continue;
        }
        match resolve(program, &items, &request.id) {
            Ok(target) => {
                if target.span.end > source.len() {
                    diagnostics.push(BatchDiagnostic {
                        id: Some(request.id.clone()),
                        message: "patch target belongs to an imported module".to_owned(),
                        span: None,
                    });
                } else {
                    resolved.push((request, target));
                }
            }
            Err(error) => diagnostics.push(BatchDiagnostic {
                id: Some(request.id.clone()),
                message: error.message,
                span: error.span,
            }),
        }
    }
    resolved.sort_by_key(|(_, target)| target.span.start);
    for window in resolved.windows(2) {
        let (left, left_target) = &window[0];
        let (right, right_target) = &window[1];
        if left_target.span.end > right_target.span.start {
            diagnostics.push(BatchDiagnostic {
                id: Some(right.id.clone()),
                message: format!("edit overlaps {}", left.id),
                span: Some(right_target.span.clone()),
            });
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    let mut candidate = source.to_owned();
    let mut targets = Vec::new();
    let mut applied_edits = Vec::new();
    for (request, target) in resolved {
        // Earlier edits leave the suffix from this target to EOF unchanged.
        let start = candidate.len() - (source.len() - target.span.start);
        let span = start..start + target.span.len();
        let result = match target.kind {
            TargetKind::Expression(context) => splice(&candidate, span, context, &request.expr),
            TargetKind::Body | TargetKind::Item(_) => {
                let text = request.expr.trim();
                let replacement = if target.kind == TargetKind::Body && !text.starts_with('{') {
                    format!("{{ {text} }}")
                } else {
                    text.to_owned()
                };
                let mut next = candidate.clone();
                next.replace_range(span, &replacement);
                Ok((next, start..start + replacement.len()))
            }
        };
        match result {
            Ok((next, expected)) => {
                targets.push(target);
                applied_edits.push(AppliedEdit {
                    id: request.id.clone(),
                    expr: request.expr.clone(),
                    span: expected,
                });
                candidate = next;
            }
            Err(error) => diagnostics.push(BatchDiagnostic {
                id: Some(request.id.clone()),
                message: error.message,
                span: error.span,
            }),
        }
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    Ok(Prepared {
        source: candidate,
        edits: applied_edits,
        targets,
    })
}

impl Prepared {
    pub fn verify_structure(&self) -> Result<()> {
        // Reject additional declarations or escaped braces before resolving
        // imports from the candidate. One replacement must occupy exactly one node.
        if self
            .targets
            .iter()
            .any(|t| !matches!(t.kind, TargetKind::Expression(_)))
        {
            let updated = parse(&self.source)?;
            let items = declarations(&updated.cst);
            for (target, edit) in self.targets.iter().zip(&self.edits) {
                if matches!(target.kind, TargetKind::Expression(_)) {
                    continue;
                }
                if !items.iter().any(|(id, item)| {
                    id == &edit.id && item.kind == target.kind && item.span == edit.span
                }) {
                    return Err(Error::at(
                        format!(
                            "replacement must be exactly one matching item or body for {}",
                            edit.id
                        ),
                        edit.span.clone(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn report(self, revision: String, patched_revision: String) -> BatchReport {
        BatchReport {
            ok: true,
            revision,
            diagnostics: Vec::new(),
            applied: Some(BatchApplied {
                patched_revision,
                source: self.source,
                edits: self.edits,
            }),
        }
    }

    pub fn verify(&self, program: &HirProgram, updated: &HirProgram) -> Result<()> {
        for (target, edit) in self.targets.iter().zip(&self.edits) {
            if !matches!(target.kind, TargetKind::Expression(_)) {
                continue;
            }
            let actual = find_expression(updated, &edit.id)?;
            if actual.expr.span != edit.span {
                return Err(Error::new(format!(
                    "patch of {} changes surrounding expression structure",
                    edit.id
                )));
            }
        }
        // Whole declarations can legitimately change HIR specializations.
        if self
            .targets
            .iter()
            .all(|t| !matches!(t.kind, TargetKind::Expression(_)))
        {
            return Ok(());
        }
        fn outside<'a>(
            program: &'a HirProgram,
            spans: &'a [Range<usize>],
        ) -> impl Iterator<Item = (String, &'static str)> + 'a {
            expressions(program, "")
                .into_iter()
                .filter(|e| {
                    spans
                        .iter()
                        .all(|span| e.span.start < span.start || e.span.end > span.end)
                })
                .map(|e| (e.qualified_id, e.kind))
        }
        let original_spans: Vec<Range<usize>> =
            self.targets.iter().map(|t| t.span.clone()).collect();
        let expected_spans: Vec<Range<usize>> = self.edits.iter().map(|e| e.span.clone()).collect();
        if !outside(program, &original_spans).eq(outside(updated, &expected_spans)) {
            return Err(Error::new(
                "batch patch changes surrounding expression structure",
            ));
        }
        Ok(())
    }
}

impl BatchReport {
    /// Structured JSON diagnostics for the batch transaction, printed on
    /// stdout whether the transaction succeeded or failed.
    pub fn to_json(&self, file: &str) -> String {
        self.to_json_with_source(file, "")
    }

    pub(super) fn to_json_with_source(&self, file: &str, source: &str) -> String {
        self.render_json(file, source, false, None, None)
    }

    pub(super) fn to_patch_json(
        &self,
        file: &str,
        brief: bool,
        written: bool,
        passed: Option<usize>,
    ) -> String {
        self.render_json(file, "", brief, Some(written), passed)
    }

    fn render_json(
        &self,
        file: &str,
        source: &str,
        brief: bool,
        written: Option<bool>,
        passed: Option<usize>,
    ) -> String {
        let mut out = String::from("{\n");
        out.push_str(&format!("  \"ok\": {},\n", self.ok));
        out.push_str(&format!("  \"file\": \"{}\",\n", json::escape(file)));
        out.push_str(&format!("  \"revision\": \"{}\",\n", self.revision));
        if let Some(applied) = &self.applied {
            out.push_str("  \"diagnostics\": [],\n");
            if let Some(passed) = passed {
                out.push_str(&format!("  \"tests_passed\": {passed},\n"));
            }
            if let Some(written) = written {
                out.push_str(&format!("  \"written\": {written},\n"));
            }
            out.push_str(&format!(
                "  \"patched_revision\": \"{}\",\n",
                applied.patched_revision
            ));
            out.push_str("  \"edits\": [");
            for (index, edit) in applied.edits.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&format!("\n    {{\"id\": \"{}\", ", json::escape(&edit.id)));
                if !brief {
                    out.push_str(&format!("\"expr\": \"{}\", ", json::escape(&edit.expr)));
                }
                out.push_str(&format!(
                    "\"span\": [{}, {}]}}",
                    edit.span.start, edit.span.end
                ));
            }
            if !applied.edits.is_empty() {
                out.push_str("\n  ");
            }
            out.push(']');
            if !brief {
                out.push_str(&format!(
                    ",\n  \"source\": \"{}\"",
                    json::escape(&applied.source)
                ));
            }
            out.push('\n');
        } else {
            out.push_str("  \"diagnostics\": [");
            for (index, diagnostic) in self.diagnostics.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                let id = diagnostic
                    .id
                    .as_ref()
                    .map(|id| format!("\"{}\"", json::escape(id)))
                    .unwrap_or_else(|| "null".to_owned());
                let detail =
                    super::error::Diagnostic::new(file, source, diagnostic.clone().into_error())
                        .json_fields(file);
                out.push_str(&format!("\n    {{\"id\":{id},{detail}}}"));
            }
            if !self.diagnostics.is_empty() {
                out.push_str("\n  ");
            }
            out.push_str("]\n");
        }
        out.push_str("}\n");
        out
    }
}
