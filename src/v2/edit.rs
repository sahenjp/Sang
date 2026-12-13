use super::error::{Error, Result};
use super::hir::{HirBlock, HirExpr, HirExprKind, HirProgram, HirStmt, Type};
use super::syntax::{parse, parse_expression, BinOp, Cst, Expr, ExprKind};
use super::token::{lex, TokenKind};

pub fn revision(source: &str) -> String {
    // FNV-1a, used as a deterministic optimistic-concurrency token rather
    // than as a cryptographic hash.
    let mut hash = 0xcbf29ce484222325u64;
    for byte in source.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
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
        HirExprKind::Field(..) => "field",
        HirExprKind::Int(_) => "int",
        HirExprKind::Bool(_) => "bool",
        HirExprKind::CStr(_) => "cstr",
        HirExprKind::Var(_) => "variable",
        HirExprKind::Unary(_, _) => "unary",
        HirExprKind::Binary(_, _, _) => "binary",
        HirExprKind::Call(_, _) => "call",
        HirExprKind::If(_, _, _) => "if",
        HirExprKind::Index(_, _) => "index",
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

fn collect_block(function: &str, block: &HirBlock, source: &str, out: &mut Vec<ExprInfo>) {
    for statement in &block.statements {
        match statement {
            HirStmt::Let(binding) => collect_expr(function, &binding.value, source, out),
            HirStmt::Assign(assign) => collect_expr(function, &assign.value, source, out),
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
            HirStmt::Eval(value) => collect_expr(function, value, source, out),
            HirStmt::FrameStore { value, .. } => collect_expr(function, value, source, out),
        }
    }
    if let Some(tail) = &block.tail {
        collect_expr(function, tail, source, out);
    }
}

fn collect_expr(function: &str, expr: &HirExpr, source: &str, out: &mut Vec<ExprInfo>) {
    let text = source
        .get(expr.span.clone())
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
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
        HirExprKind::Field(value, _) | HirExprKind::Unary(_, value) => {
            collect_expr(function, value, source, out)
        }
        HirExprKind::Binary(_, left, right) => {
            collect_expr(function, left, source, out);
            collect_expr(function, right, source, out);
        }
        HirExprKind::Call(_, args) => {
            for arg in args {
                collect_expr(function, arg, source, out);
            }
        }
        HirExprKind::If(condition, then_block, else_block) => {
            collect_expr(function, condition, source, out);
            collect_block(function, then_block, source, out);
            collect_block(function, else_block, source, out);
        }
        HirExprKind::Index(base, index) => {
            collect_expr(function, base, source, out);
            collect_expr(function, index, source, out);
        }
        HirExprKind::Len(value) | HirExprKind::Arg(value) | HirExprKind::WriteByte(value) => {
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
        | HirExprKind::Bool(_)
        | HirExprKind::CStr(_)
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

pub fn inspect(program: &HirProgram, source: &str, _cst: &Cst) -> String {
    let mut out = format!("revision: {}\n", revision(source));
    for expr in expressions(program, source) {
        if expr.span.end > source.len() {
            continue;
        }
        out.push_str(&format!(
            "expr {} type={} kind={} span={}..{} text={}\n",
            expr.qualified_id,
            program.structs.type_name(expr.ty),
            expr.kind,
            expr.span.start,
            expr.span.end,
            expr.text
        ));
    }
    out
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
                HirStmt::Assign(assign) => find_in_expr(&assign.value, local, OperandContext::None),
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
                HirStmt::Eval(value) => find_in_expr(value, local, OperandContext::None),
                HirStmt::FrameStore { value, .. } => {
                    find_in_expr(value, local, OperandContext::None)
                }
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
            HirExprKind::Unary(_, value) => find_in_expr(value, local, OperandContext::Unary),
            HirExprKind::Binary(op, left, right) => {
                find_in_expr(left, local, OperandContext::BinaryLeft(*op))
                    .or_else(|| find_in_expr(right, local, OperandContext::BinaryRight(*op)))
            }
            HirExprKind::Call(_, args) => args
                .iter()
                .find_map(|arg| find_in_expr(arg, local, OperandContext::None)),
            HirExprKind::If(condition, then_block, else_block) => {
                find_in_expr(condition, local, OperandContext::None)
                    .or_else(|| block_expr(then_block, local))
                    .or_else(|| block_expr(else_block, local))
            }
            HirExprKind::Index(base, index) => find_in_expr(base, local, OperandContext::None)
                .or_else(|| find_in_expr(index, local, OperandContext::None)),
            HirExprKind::Len(value) | HirExprKind::Arg(value) | HirExprKind::WriteByte(value) => {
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
            | HirExprKind::Bool(_)
            | HirExprKind::CStr(_)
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
    let (candidate, expected) = prepare_patch(
        source,
        qualified_id,
        expected_revision,
        replacement,
        program,
    )?;
    validate(&candidate)?;
    let updated = super::hir::lower(&parse(&candidate)?.program)?;
    verify_patch(qualified_id, program, &updated, expected)?;
    Ok(candidate)
}

pub(super) fn prepare_patch(
    source: &str,
    qualified_id: &str,
    expected_revision: &str,
    replacement: &str,
    program: &HirProgram,
) -> Result<(String, std::ops::Range<usize>)> {
    let actual_revision = revision(source);
    if expected_revision != actual_revision {
        return Err(Error::new(format!(
            "stale revision: expected {expected_revision}, current {actual_revision}"
        )));
    }
    let target = find_expression(program, qualified_id)?;
    if target.expr.span.end > source.len() {
        return Err(Error::new("patch target belongs to an imported module"));
    }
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
    if replacement_needs_parentheses(&replacement_expr, replacement, target.context) {
        insertion = format!("({insertion})");
    } else {
        let before = source.as_bytes()[..target.expr.span.start].last().copied();
        let after = source.as_bytes()[target.expr.span.end..].first().copied();
        if word_merge(before, insertion.as_bytes().first().copied()) {
            insertion.insert(0, ' ');
        }
        if word_merge(insertion.as_bytes().last().copied(), after) {
            insertion.push(' ');
        }
    }

    let before = &source[..target.expr.span.start];
    let after = &source[target.expr.span.end..];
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

pub(super) fn verify_patch(
    qualified_id: &str,
    program: &HirProgram,
    updated: &HirProgram,
    expected: std::ops::Range<usize>,
) -> Result<()> {
    // Compilation alone can accept an edit that consumed a sibling. Require
    // the same path to cover exactly the replacement and retain the ordered
    // expression paths and kinds outside the edited subtree.
    let target = find_expression(program, qualified_id)?;
    let actual = find_expression(updated, qualified_id)?;
    let outside = |program: &HirProgram, span: std::ops::Range<usize>| {
        // Omit source text since ancestor text and byte offsets can change.
        expressions(program, "")
            .into_iter()
            .filter(move |e| e.span.start < span.start || e.span.end > span.end)
            .map(|e| (e.qualified_id, e.kind))
    };
    if actual.expr.span != expected
        || !outside(program, target.expr.span.clone()).eq(outside(updated, expected))
    {
        return Err(Error::new("patch changes surrounding expression structure"));
    }
    Ok(())
}
