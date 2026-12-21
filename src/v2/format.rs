use super::syntax::{Block, Cst, CstElement, CstNode, Expr, ExprKind, NodeKind, Parsed, Stmt};
use super::token::{Token, TokenKind};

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
            | TokenKind::Quoted
            | TokenKind::Escaped
            | TokenKind::Int
            | TokenKind::Float
            | TokenKind::Fn
            | TokenKind::Struct
            | TokenKind::Enum
            | TokenKind::Match
            | TokenKind::Effect
            | TokenKind::Op
            | TokenKind::Perform
            | TokenKind::Handle
            | TokenKind::With
            | TokenKind::Resume
            | TokenKind::Let
            | TokenKind::Mut
            | TokenKind::Break
            | TokenKind::Continue
            | TokenKind::While
            | TokenKind::For
            | TokenKind::In
            | TokenKind::If
            | TokenKind::Else
            | TokenKind::True
            | TokenKind::False
            | TokenKind::I64Ty
            | TokenKind::F64Ty
    )
}

fn is_operator(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Eq
            | TokenKind::FatArrow
            | TokenKind::Plus
            | TokenKind::Minus
            | TokenKind::Star
            | TokenKind::Slash
            | TokenKind::Percent
            | TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::SlashEq
            | TokenKind::PercentEq
            | TokenKind::EqEq
            | TokenKind::AndAnd
            | TokenKind::BangEq
            | TokenKind::Lt
            | TokenKind::LtEq
            | TokenKind::Gt
            | TokenKind::GtEq
    )
}

/// Compound assignment operators: after one of these a `-` is unary.
fn is_compound_assign(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::PlusEq
            | TokenKind::MinusEq
            | TokenKind::StarEq
            | TokenKind::SlashEq
            | TokenKind::PercentEq
    )
}

fn trailing_comment_follows(tokens: &[Token], index: usize) -> bool {
    let mut index = index + 1;
    loop {
        let Some(token) = tokens.get(index) else {
            return false;
        };
        match token.kind {
            TokenKind::Semicolon => index += 1,
            TokenKind::Whitespace if !token.text.contains('\n') && !token.text.contains('\r') => {
                index += 1;
            }
            TokenKind::Comment => return true,
            _ => return false,
        }
    }
}

fn collect_block_semicolons(block: &Block, insert: &mut Vec<usize>) {
    for statement in &block.statements {
        match statement {
            Stmt::Let(binding) => {
                collect_expr_semicolons(&binding.value, insert);
                insert.push(binding.value.span.end);
            }
            Stmt::Assign(assign) => {
                collect_expr_semicolons(&assign.value, insert);
                insert.push(assign.value.span.end);
            }
            Stmt::IndexAssign(assign) => {
                collect_expr_semicolons(&assign.index, insert);
                collect_expr_semicolons(&assign.value, insert);
                insert.push(assign.value.span.end);
            }
            Stmt::While {
                condition, body, ..
            } => {
                collect_expr_semicolons(condition, insert);
                collect_block_semicolons(body, insert);
            }
            Stmt::For(loop_stmt) => {
                collect_expr_semicolons(&loop_stmt.start, insert);
                collect_expr_semicolons(&loop_stmt.end, insert);
                collect_block_semicolons(&loop_stmt.body, insert);
            }
            Stmt::Break(span) => insert.push(span.start + "break".len()),
            Stmt::Continue(span) => insert.push(span.start + "continue".len()),
            Stmt::Eval(eval) => {
                collect_expr_semicolons(&eval.value, insert);
                insert.push(eval.value.span.end);
            }
        }
    }
    if let Some(tail) = &block.tail {
        collect_expr_semicolons(tail, insert);
    }
}

fn collect_expr_semicolons(expr: &Expr, insert: &mut Vec<usize>) {
    match &expr.kind {
        ExprKind::Struct(_, _, fields) => {
            for field in fields {
                collect_expr_semicolons(&field.value, insert);
            }
        }
        ExprKind::Try(value) | ExprKind::Field(value, ..) | ExprKind::Unary(_, value) => {
            collect_expr_semicolons(value, insert)
        }
        ExprKind::Binary(_, left, right) => {
            collect_expr_semicolons(left, insert);
            collect_expr_semicolons(right, insert);
        }
        ExprKind::Lambda(_, _, body) => collect_block_semicolons(body, insert),
        ExprKind::Invoke(callee, args) => {
            collect_expr_semicolons(callee, insert);
            for arg in args {
                collect_expr_semicolons(arg, insert);
            }
        }
        ExprKind::Call(_, _, args, _) | ExprKind::Variant(_, _, _, args) => {
            for arg in args {
                collect_expr_semicolons(arg, insert);
            }
        }
        ExprKind::Match(value, arms) => {
            collect_expr_semicolons(value, insert);
            for arm in arms {
                collect_block_semicolons(&arm.body, insert);
            }
        }
        ExprKind::If(condition, then_block, else_block) => {
            collect_expr_semicolons(condition, insert);
            collect_block_semicolons(then_block, insert);
            collect_block_semicolons(else_block, insert);
        }
        ExprKind::Subslice(base, start, end) => {
            collect_expr_semicolons(base, insert);
            collect_expr_semicolons(start, insert);
            collect_expr_semicolons(end, insert);
        }
        ExprKind::Index(base, index) => {
            collect_expr_semicolons(base, insert);
            collect_expr_semicolons(index, insert);
        }
        ExprKind::Perform(_, _, args) => {
            for arg in args {
                collect_expr_semicolons(arg, insert);
            }
        }
        ExprKind::Handle(body, arms) => {
            collect_block_semicolons(body, insert);
            for arm in arms {
                collect_block_semicolons(&arm.body, insert);
            }
        }
        ExprKind::Resume(value) => collect_expr_semicolons(value, insert),
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Bool(_)
        | ExprKind::CStr(_)
        | ExprKind::Var(_) => {}
    }
}

/// `<`/`>` pairs that delimit a generic argument list, so declarations keep
/// `fn id<T>(x T) T` and types keep `Box<i64>` instead of reading as
/// comparisons. A pair counts only when the name before `<` is an identifier
/// and the token after the matching `>` continues a type or a call.
fn generic_angles(tokens: &[Token]) -> std::collections::HashSet<usize> {
    use std::collections::HashSet;

    let mut tight = HashSet::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.kind != TokenKind::Lt {
            continue;
        }
        let previous = tokens[..index]
            .iter()
            .rev()
            .find(|token| !token.kind.is_trivia())
            .map(|token| token.kind);
        if previous != Some(TokenKind::Ident) {
            continue;
        }
        let mut depth = 0usize;
        let mut close = None;
        for (offset, inner) in tokens[index..].iter().enumerate() {
            match inner.kind {
                TokenKind::Lt => depth += 1,
                TokenKind::Gt => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        close = Some(index + offset);
                        break;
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
                kind if kind.is_trivia() => {}
                _ => break,
            }
        }
        let Some(close) = close else {
            continue;
        };
        let next = tokens[close + 1..]
            .iter()
            .find(|token| !token.kind.is_trivia())
            .map(|token| token.kind);
        if matches!(
            next,
            Some(
                TokenKind::LParen
                    | TokenKind::LBrace
                    | TokenKind::ColonColon
                    | TokenKind::Comma
                    | TokenKind::Eq
                    | TokenKind::RParen
                    | TokenKind::Gt
                    | TokenKind::RBrace
                    | TokenKind::LBracket
                    | TokenKind::Pipe
                    | TokenKind::Semicolon
            )
        ) {
            tight.insert(index);
            tight.insert(close);
        }
    }
    tight
}

/// Token indices of one `Param` node's type: everything after the leading
/// `Ident (, Ident)*` name run. Trivia between names is skipped, so a name is
/// never mistaken for part of the type.
fn param_type_tokens(cst: &Cst, param: &CstNode) -> Vec<usize> {
    let children = &param.children;
    let kind = |child: Option<&CstElement>| match child {
        Some(CstElement::Token(index)) => cst.tokens[*index].kind,
        _ => TokenKind::Unknown,
    };
    let trivia = |child: Option<&CstElement>| match child {
        Some(CstElement::Token(index)) => cst.tokens[*index].kind.is_trivia(),
        _ => false,
    };
    // Skip leading trivia, then the first name.
    let mut index = 0usize;
    while trivia(children.get(index)) {
        index += 1;
    }
    if matches!(children.get(index), Some(CstElement::Token(_))) {
        index += 1;
    }
    // More names: trivia, Comma, trivia, Ident.
    loop {
        let mut lookahead = index;
        while trivia(children.get(lookahead)) {
            lookahead += 1;
        }
        if kind(children.get(lookahead)) != TokenKind::Comma {
            break;
        }
        lookahead += 1;
        while trivia(children.get(lookahead)) {
            lookahead += 1;
        }
        if kind(children.get(lookahead)) != TokenKind::Ident {
            break;
        }
        index = lookahead + 1;
    }
    children[index..]
        .iter()
        .filter_map(|child| match child {
            CstElement::Token(token) if !cst.tokens[*token].kind.is_trivia() => Some(*token),
            _ => None,
        })
        .collect()
}

fn param_type_text(cst: &Cst, param: &CstNode) -> String {
    param_type_tokens(cst, param)
        .iter()
        .map(|index| cst.tokens[*index].text.as_str())
        .collect()
}

/// Canonical grouped parameters: consecutive parameters sharing one type print
/// as `a, b i64`, so every type but the last in a run is dropped.
fn grouped_param_drops(cst: &Cst) -> std::collections::HashSet<usize> {
    use std::collections::HashSet;

    fn walk(node: &CstNode, cst: &Cst, drop: &mut HashSet<usize>) {
        if node.kind == NodeKind::ParamList {
            let params: Vec<&CstNode> = node
                .children
                .iter()
                .filter_map(|child| match child {
                    CstElement::Node(child) if child.kind == NodeKind::Param => Some(child),
                    _ => None,
                })
                .collect();
            let mut start = 0usize;
            while start < params.len() {
                let mut end = start;
                while end + 1 < params.len()
                    && param_type_text(cst, params[end]) == param_type_text(cst, params[end + 1])
                {
                    end += 1;
                }
                for param in &params[start..end] {
                    drop.extend(param_type_tokens(cst, param));
                }
                start = end + 1;
            }
        }
        for child in &node.children {
            if let CstElement::Node(child) = child {
                walk(child, cst, drop);
            }
        }
    }

    let mut drop = HashSet::new();
    walk(&cst.root, cst, &mut drop);
    drop
}

/// Print a canonical token-level layout. Trivia is not copied wholesale, but
/// every comment token is retained exactly once and in source order. Optional
/// semicolons are normalized: `let`, `mut`, and assignment statements always
/// end with one and block tail expressions never do. Consecutive parameters
/// of the same type are grouped as `a, b i64`.
pub fn format(parsed: &Parsed) -> String {
    fn layout(node: &CstNode, starts: &mut Vec<usize>, parents: &mut [NodeKind]) {
        if matches!(
            node.kind,
            NodeKind::Field
                | NodeKind::Import
                | NodeKind::VariantDef
                | NodeKind::MatchArm
                | NodeKind::Function
                | NodeKind::StructDef
                | NodeKind::EnumDef
                | NodeKind::EffectDef
                | NodeKind::OpDef
                | NodeKind::HandleArm
        ) {
            starts.push(node.span.start);
        }
        for child in &node.children {
            match child {
                CstElement::Node(child) => layout(child, starts, parents),
                CstElement::Token(i) => parents[*i] = node.kind,
            }
        }
    }
    let cst = &parsed.cst;
    let mut starts = Vec::new();
    // The same punctuation also occurs in lambda parameters and effect lists.
    let mut parents = vec![NodeKind::Root; cst.tokens.len()];
    layout(&cst.root, &mut starts, &mut parents);
    let mut inserted_semicolons = Vec::new();
    for function in &parsed.program.functions {
        if let Some(body) = &function.body {
            collect_block_semicolons(body, &mut inserted_semicolons);
        }
    }
    let tight_angles = generic_angles(&cst.tokens);
    let dropped_params = grouped_param_drops(cst);
    let mut out = String::new();
    let mut depth = 0usize;
    let mut previous: Option<TokenKind> = None;
    let mut newline_before = false;
    let mut in_lambda_params = false;
    let tokens = &cst.tokens;
    for (index, token) in tokens.iter().enumerate() {
        if token.kind == TokenKind::Whitespace {
            newline_before |= token.text.contains('\n') || token.text.contains('\r');
            continue;
        }
        if dropped_params.contains(&index) {
            continue;
        }
        if starts.binary_search(&token.span.start).is_ok() {
            newline(&mut out);
        }
        // Layout follows the normalized separators, including after a loop
        // whose optional semicolon will disappear.
        let mut following = tokens[index + 1..]
            .iter()
            .filter(|next| !matches!(next.kind, TokenKind::Whitespace | TokenKind::Semicolon));
        let next_token = following.next();
        let next_significant = next_token.map(|next| next.kind);
        let before_cast = next_token.is_some_and(|next| next.text == "as")
            && following
                .find(|next| !next.kind.is_trivia())
                .is_some_and(|ty| matches!(ty.kind, TokenKind::I64Ty | TokenKind::F64Ty));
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
                if depth == 0
                    && matches!(
                        next_significant,
                        Some(
                            TokenKind::Fn | TokenKind::Struct | TokenKind::Enum | TokenKind::Effect
                        )
                    )
                {
                    out.push_str("\n\n");
                } else if before_cast
                    || matches!(next_significant, Some(TokenKind::Else | TokenKind::With))
                {
                    out.push(' ');
                }
            }
            TokenKind::Semicolon => continue,
            TokenKind::Comma | TokenKind::Colon => {
                while out.ends_with(' ') {
                    out.pop();
                }
                out.push_str(&token.text);
                out.push(' ');
            }
            TokenKind::Pipe if parents[index] == NodeKind::BinaryExpr => {
                if previous == Some(TokenKind::Pipe) {
                    out.push_str("| ");
                } else {
                    indent(&mut out, depth);
                    if !out.ends_with(' ') && !out.ends_with('\n') {
                        out.push(' ');
                    }
                    out.push('|');
                }
            }
            TokenKind::Pipe => {
                indent(&mut out, depth);
                out.push('|');
                if in_lambda_params {
                    out.push(' ');
                }
                in_lambda_params = !in_lambda_params;
            }
            TokenKind::LParen | TokenKind::RParen | TokenKind::RBracket => {
                indent(&mut out, depth);
                out.push_str(&token.text);
            }
            TokenKind::LBracket => {
                indent(&mut out, depth);
                if !matches!(
                    parents[index],
                    NodeKind::IndexExpr | NodeKind::IndexAssignStmt
                ) && !out.ends_with(' ')
                    && !out.ends_with('\n')
                    && !out.is_empty()
                {
                    out.push(' ');
                }
                out.push('[');
            }
            TokenKind::Question | TokenKind::DotDot | TokenKind::Dot | TokenKind::ColonColon => {
                indent(&mut out, depth);
                out.push_str(&token.text);
            }
            TokenKind::Bang if parents[index] == NodeKind::UnaryExpr => {
                indent(&mut out, depth);
                if matches!(previous, Some(TokenKind::If | TokenKind::While)) {
                    out.push(' ');
                }
                out.push('!');
            }
            TokenKind::Bang => {
                indent(&mut out, depth);
                if !out.ends_with(' ') && !out.ends_with('\n') && !out.is_empty() {
                    out.push(' ');
                }
                out.push('!');
            }
            kind if is_operator(kind) && tight_angles.contains(&index) => {
                if kind == TokenKind::Gt {
                    while out.ends_with(' ') {
                        out.pop();
                    }
                }
                out.push_str(&token.text);
            }
            kind if is_operator(kind) => {
                indent(&mut out, depth);
                let unary_minus = kind == TokenKind::Minus
                    && matches!(
                        previous,
                        None | Some(
                            TokenKind::LParen
                                | TokenKind::Pipe
                                | TokenKind::LBrace
                                | TokenKind::LBracket
                                | TokenKind::Comma
                                | TokenKind::Colon
                                | TokenKind::FatArrow
                                | TokenKind::Semicolon
                                | TokenKind::Eq
                                | TokenKind::Plus
                                | TokenKind::Minus
                                | TokenKind::Star
                                | TokenKind::Slash
                                | TokenKind::Percent
                                | TokenKind::EqEq
                                | TokenKind::AndAnd
                                | TokenKind::BangEq
                                | TokenKind::Lt
                                | TokenKind::LtEq
                                | TokenKind::Gt
                                | TokenKind::GtEq
                        )
                    )
                    || (kind == TokenKind::Minus && previous.is_some_and(is_compound_assign));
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
                let separated = previous.is_some_and(is_word)
                    || matches!(
                        previous,
                        Some(TokenKind::RParen | TokenKind::RBracket | TokenKind::Question)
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
        let statement_end = inserted_semicolons.contains(&token.span.end);
        if statement_end {
            while out.ends_with(' ') {
                out.pop();
            }
            out.push(';');
            if !trailing_comment_follows(tokens, index) {
                newline(&mut out);
            }
        }
        if token.kind != TokenKind::Comment {
            // A closing brace followed by a token that cannot continue an
            // expression starts a new line. Operators, commas, brackets and
            // parentheses intentionally stay adjacent so expression grammar
            // remains compact.
            if token.kind == TokenKind::RBrace
                && !statement_end
                && !before_cast
                && depth > 0
                && !matches!(
                    next_significant,
                    Some(TokenKind::Else)
                        | Some(TokenKind::With)
                        | Some(TokenKind::Comma)
                        | Some(TokenKind::Dot)
                        | Some(TokenKind::Question)
                        | Some(TokenKind::LParen)
                        | Some(TokenKind::RParen)
                        | Some(TokenKind::RBracket)
                        | Some(TokenKind::Plus)
                        | Some(TokenKind::Minus)
                        | Some(TokenKind::Star)
                        | Some(TokenKind::Slash)
                        | Some(TokenKind::Percent)
                        | Some(TokenKind::EqEq)
                        | Some(TokenKind::AndAnd | TokenKind::Pipe | TokenKind::BangEq)
                        | Some(TokenKind::Lt)
                        | Some(TokenKind::LtEq)
                        | Some(TokenKind::Gt)
                        | Some(TokenKind::GtEq)
                )
            {
                newline(&mut out);
            }
        }
        previous = Some(if statement_end {
            TokenKind::Semicolon
        } else {
            token.kind
        });
        newline_before = false;
    }
    newline(&mut out);
    out
}
