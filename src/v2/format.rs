use super::syntax::{Block, Expr, ExprKind, Parsed};
use super::token::TokenKind;

fn newline(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
    if !out.ends_with('\n') && !out.is_empty() {
        out.push('\n');
    }
}

fn indent(out: &mut String, depth: usize) {
    if out.ends_with('\n') || out.is_empty() {
        for _ in 0..depth {
            out.push_str("    ");
        }
    }
}

fn is_word(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Ident
            | TokenKind::Int
            | TokenKind::Fn
            | TokenKind::Let
            | TokenKind::If
            | TokenKind::Else
            | TokenKind::I64Ty
    )
}

fn is_operator(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Eq
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::EqEq
            | TokenKind::BangEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
    )
}

fn collect_block_semicolons(
    block: &Block,
    source: &str,
    keep: &mut Vec<usize>,
    insert: &mut Vec<usize>,
) {
    for binding in &block.lets {
        collect_expr_semicolons(&binding.value, source, keep, insert);
        if binding.span.end > 0 && source.as_bytes().get(binding.span.end - 1) == Some(&b';') {
            keep.push(binding.span.end - 1);
        } else {
            insert.push(binding.span.end);
        }
    }
    collect_expr_semicolons(&block.tail, source, keep, insert);
}

fn collect_expr_semicolons(
    expr: &Expr,
    source: &str,
    keep: &mut Vec<usize>,
    insert: &mut Vec<usize>,
) {
    match &expr.kind {
        ExprKind::Unary(_, value) => collect_expr_semicolons(value, source, keep, insert),
        ExprKind::Binary(_, left, right) => {
            collect_expr_semicolons(left, source, keep, insert);
            collect_expr_semicolons(right, source, keep, insert);
        }
        ExprKind::Call(_, args) => {
            for arg in args {
                collect_expr_semicolons(arg, source, keep, insert);
            }
        }
        ExprKind::If(condition, then_block, else_block) => {
            collect_expr_semicolons(condition, source, keep, insert);
            collect_block_semicolons(then_block, source, keep, insert);
            collect_block_semicolons(else_block, source, keep, insert);
        }
        ExprKind::Int(_) | ExprKind::Var(_) => {}
    }
}

/// Print a canonical token-level layout. Trivia is not copied wholesale, but
/// every comment token is retained exactly once and in source order. Optional
/// semicolons are normalized: `let` statements always end with one and block
/// tail expressions never do.
pub fn format(parsed: &Parsed) -> String {
    let cst = &parsed.cst;
    let source = cst.source_text();
    let mut kept_semicolons = Vec::new();
    let mut inserted_semicolons = Vec::new();
    for function in &parsed.program.functions {
        collect_block_semicolons(
            &function.body,
            &source,
            &mut kept_semicolons,
            &mut inserted_semicolons,
        );
    }
    let mut out = String::new();
    let mut depth = 0usize;
    let mut previous: Option<TokenKind> = None;
    let mut newline_before = false;
    let tokens = &cst.tokens;
    for (index, token) in tokens.iter().enumerate() {
        if token.kind == TokenKind::Whitespace {
            newline_before |= token.text.contains('\n') || token.text.contains('\r');
            continue;
        }
        let next_significant = tokens[index + 1..]
            .iter()
            .find(|next| next.kind != TokenKind::Whitespace)
            .map(|next| next.kind);
        match token.kind {
            TokenKind::Comment => {
                if out.ends_with('\n') || out.is_empty() {
                    indent(&mut out, depth);
                } else if newline_before || previous.is_none() {
                    newline(&mut out);
                    indent(&mut out, depth);
                } else if !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push_str(token.text.trim_end());
                newline(&mut out);
            }
            TokenKind::LBrace => {
                indent(&mut out, depth);
                if !out.ends_with(' ') && !out.ends_with('\n') && !out.is_empty() {
                    out.push(' ');
                }
                out.push('{');
                depth += 1;
                newline(&mut out);
            }
            TokenKind::RBrace => {
                newline(&mut out);
                depth = depth.saturating_sub(1);
                indent(&mut out, depth);
                out.push('}');
                if depth == 0 && next_significant == Some(TokenKind::Fn) {
                    out.push_str("\n\n");
                } else if next_significant == Some(TokenKind::Else) {
                    out.push(' ');
                }
            }
            TokenKind::Semicolon => {
                if kept_semicolons.contains(&token.span.start) {
                    while out.ends_with(' ') {
                        out.pop();
                    }
                    out.push(';');
                    newline(&mut out);
                }
            }
            TokenKind::Comma => {
                while out.ends_with(' ') {
                    out.pop();
                }
                out.push(',');
                out.push(' ');
            }
            TokenKind::LParen | TokenKind::RParen => {
                indent(&mut out, depth);
                out.push_str(&token.text);
            }
            kind if is_operator(kind) => {
                indent(&mut out, depth);
                let unary_minus = kind == TokenKind::Minus
                    && matches!(
                        previous,
                        None | Some(
                            TokenKind::LParen
                                | TokenKind::LBrace
                                | TokenKind::Comma
                                | TokenKind::Semicolon
                                | TokenKind::Eq
                                | TokenKind::Plus
                                | TokenKind::Minus
                                | TokenKind::Star
                                | TokenKind::Slash
                                | TokenKind::Percent
                                | TokenKind::EqEq
                                | TokenKind::BangEq
                                | TokenKind::Lt
                                | TokenKind::LtEq
                                | TokenKind::Gt
                                | TokenKind::GtEq
                        )
                    );
                if !unary_minus && !out.ends_with(' ') && !out.ends_with('\n') && !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&token.text);
                if !unary_minus {
                    out.push(' ');
                }
            }
            kind if is_word(kind) => {
                indent(&mut out, depth);
                let separated = matches!(
                    previous,
                    Some(
                        TokenKind::Ident
                            | TokenKind::Int
                            | TokenKind::Fn
                            | TokenKind::Let
                            | TokenKind::If
                            | TokenKind::Else
                            | TokenKind::I64Ty
                            | TokenKind::RParen
                    )
                );
                if separated && !out.ends_with(' ') && !out.ends_with('\n') {
                    out.push(' ');
                }
                out.push_str(&token.text);
            }
            TokenKind::Unknown => {
                indent(&mut out, depth);
                out.push_str(&token.text);
            }
            TokenKind::Whitespace => unreachable!(),
            _ => {}
        }
        if inserted_semicolons.contains(&token.span.end) {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push(';');
            newline(&mut out);
        }
        if token.kind != TokenKind::Comment {
            // A closing brace followed by a token that cannot continue an
            // expression starts a new line. Operators, commas and parentheses
            // intentionally stay adjacent so expression grammar remains compact.
            if token.kind == TokenKind::RBrace
                && depth > 0
                && !matches!(
                    next_significant,
                    Some(TokenKind::Else)
                        | Some(TokenKind::Comma)
                        | Some(TokenKind::RParen)
                        | Some(TokenKind::Semicolon)
                        | Some(TokenKind::Plus)
                        | Some(TokenKind::Minus)
                        | Some(TokenKind::Star)
                        | Some(TokenKind::Slash)
                        | Some(TokenKind::Percent)
                        | Some(TokenKind::EqEq)
                        | Some(TokenKind::BangEq)
                        | Some(TokenKind::Lt)
                        | Some(TokenKind::LtEq)
                        | Some(TokenKind::Gt)
                        | Some(TokenKind::GtEq)
                )
            {
                newline(&mut out);
            }
        }
        previous = Some(token.kind);
        newline_before = false;
    }
    newline(&mut out);
    out
}
