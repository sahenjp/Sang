use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Whitespace,
    Comment,
    Ident,
    Int,
    Float,
    Quoted,
    Escaped,
    Fn,
    Pipe,
    AndAnd,
    Struct,
    Enum,
    Match,
    Effect,
    Op,
    Perform,
    Handle,
    With,
    Resume,
    Let,
    Mut,
    For,
    While,
    Break,
    Continue,
    In,
    If,
    Else,
    True,
    False,
    I64Ty,
    F64Ty,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semicolon,
    DotDot,
    Dot,
    Colon,
    ColonColon,
    Bang,
    Question,
    FatArrow,
    Eq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Unknown,
}

impl TokenKind {
    pub fn is_trivia(self) -> bool {
        matches!(self, Self::Whitespace | Self::Comment)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub span: Range<usize>,
}

fn keyword(text: &str) -> TokenKind {
    match text {
        "struct" => TokenKind::Struct,
        "enum" => TokenKind::Enum,
        "match" => TokenKind::Match,
        "effect" => TokenKind::Effect,
        "op" => TokenKind::Op,
        "perform" => TokenKind::Perform,
        "handle" => TokenKind::Handle,
        "with" => TokenKind::With,
        "resume" => TokenKind::Resume,
        "fn" => TokenKind::Fn,
        "let" => TokenKind::Let,
        "mut" => TokenKind::Mut,
        "for" => TokenKind::For,
        "while" => TokenKind::While,
        "break" => TokenKind::Break,
        "continue" => TokenKind::Continue,
        "in" => TokenKind::In,
        "if" => TokenKind::If,
        "else" => TokenKind::Else,
        "true" => TokenKind::True,
        "false" => TokenKind::False,
        "i64" => TokenKind::I64Ty,
        "f64" => TokenKind::F64Ty,
        _ => TokenKind::Ident,
    }
}

/// Tokenize the complete input. Whitespace and comments are tokens too, so
/// concatenating all token text reproduces the source byte-for-byte.
pub fn lex(source: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut offset = 0usize;
    while offset < source.len() {
        let rest = &source[offset..];
        let Some(first) = rest.chars().next() else {
            break;
        };
        let start = offset;
        let mut end = offset + first.len_utf8();
        let kind = if first.is_whitespace() {
            while end < source.len() {
                let Some(ch) = source[end..].chars().next() else {
                    break;
                };
                if !ch.is_whitespace() {
                    break;
                }
                end += ch.len_utf8();
            }
            TokenKind::Whitespace
        } else if first == '"' || rest.starts_with("e\"") {
            let escapes = first == 'e';
            end += usize::from(escapes);
            let mut kind = TokenKind::Unknown;
            let mut escaped = false;
            for ch in source[end..].chars() {
                if matches!(ch, '\r' | '\n') {
                    break;
                }
                end += ch.len_utf8();
                if escaped {
                    escaped = false;
                } else if escapes && ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    kind = if escapes {
                        TokenKind::Escaped
                    } else {
                        TokenKind::Quoted
                    };
                    break;
                }
            }
            kind
        } else if first == '#' || rest.starts_with("//") {
            if rest.starts_with("//") {
                end = offset + 2;
            }
            while end < source.len() {
                let Some(ch) = source[end..].chars().next() else {
                    break;
                };
                if ch == '\n' || ch == '\r' {
                    break;
                }
                end += ch.len_utf8();
            }
            TokenKind::Comment
        } else if first.is_ascii_alphabetic() || first == '_' {
            while end < source.len() {
                let Some(ch) = source[end..].chars().next() else {
                    break;
                };
                if !(ch.is_ascii_alphanumeric() || ch == '_') {
                    break;
                }
                end += ch.len_utf8();
            }
            keyword(&source[start..end])
        } else if first.is_ascii_digit() {
            let bytes = source.as_bytes();
            while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                end += 1;
            }
            let mut kind = TokenKind::Int;
            // A dot starts a fraction only when followed by a digit.
            if bytes.get(end) == Some(&b'.') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
                kind = TokenKind::Float;
                end += 1;
                while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
            }
            if matches!(bytes.get(end), Some(b'e' | b'E')) {
                end += 1;
                if matches!(bytes.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
                let exponent = end;
                while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
                kind = if exponent == end {
                    TokenKind::Unknown
                } else {
                    TokenKind::Float
                };
            }
            kind
        } else {
            match first {
                '(' => TokenKind::LParen,
                ')' => TokenKind::RParen,
                '{' => TokenKind::LBrace,
                '}' => TokenKind::RBrace,
                '[' => TokenKind::LBracket,
                ']' => TokenKind::RBracket,
                ',' => TokenKind::Comma,
                ';' => TokenKind::Semicolon,
                ':' if rest.starts_with("::") => {
                    end += 1;
                    TokenKind::ColonColon
                }
                ':' => TokenKind::Colon,
                '.' => {
                    if rest.starts_with("..") {
                        end = offset + 2;
                        TokenKind::DotDot
                    } else {
                        TokenKind::Dot
                    }
                }
                '+' if rest.starts_with("+=") => {
                    end += 1;
                    TokenKind::PlusEq
                }
                '+' => TokenKind::Plus,
                '?' => TokenKind::Question,
                '-' if rest.starts_with("-=") => {
                    end += 1;
                    TokenKind::MinusEq
                }
                '-' => TokenKind::Minus,
                '*' if rest.starts_with("*=") => {
                    end += 1;
                    TokenKind::StarEq
                }
                '*' => TokenKind::Star,
                '/' if rest.starts_with("/=") => {
                    end += 1;
                    TokenKind::SlashEq
                }
                '/' => TokenKind::Slash,
                '%' if rest.starts_with("%=") => {
                    end += 1;
                    TokenKind::PercentEq
                }
                '%' => TokenKind::Percent,
                '&' if rest.starts_with("&&") => {
                    end += 1;
                    TokenKind::AndAnd
                }
                '|' => TokenKind::Pipe,
                '=' if rest.starts_with("=>") => {
                    end += 1;
                    TokenKind::FatArrow
                }
                '=' => {
                    if rest.starts_with("==") {
                        end = offset + 2;
                        TokenKind::EqEq
                    } else {
                        TokenKind::Eq
                    }
                }
                '!' => {
                    if rest.starts_with("!=") {
                        end = offset + 2;
                        TokenKind::BangEq
                    } else {
                        TokenKind::Bang
                    }
                }
                '<' => {
                    if rest.starts_with("<=") {
                        end = offset + 2;
                        TokenKind::LtEq
                    } else {
                        TokenKind::Lt
                    }
                }
                '>' => {
                    if rest.starts_with(">=") {
                        end = offset + 2;
                        TokenKind::GtEq
                    } else {
                        TokenKind::Gt
                    }
                }
                _ => TokenKind::Unknown,
            }
        };
        tokens.push(Token {
            kind,
            text: source[start..end].to_owned(),
            span: start..end,
        });
        offset = end;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenization_is_lossless() {
        let src = "// x\nfn main() i64 { mut a = buffer(2, 0); a[0] = 1; for i in 0..2 { a[i] = i; } a[1] } # tail\n";
        let tokens = lex(src);
        assert_eq!(
            tokens.iter().map(|t| t.text.as_str()).collect::<String>(),
            src
        );
    }

    #[test]
    fn compound_assignment_operators_lex_as_single_tokens() {
        let src = "a += 1; b -= 2; c *= 3; d /= 4; e %= 5; a + = 6; a <= b; a == b";
        let kinds: Vec<TokenKind> = lex(src)
            .into_iter()
            .filter(|token| !token.kind.is_trivia())
            .map(|token| token.kind)
            .collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Ident,
                TokenKind::PlusEq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::MinusEq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::StarEq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::SlashEq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::PercentEq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::Plus,
                TokenKind::Eq,
                TokenKind::Int,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::LtEq,
                TokenKind::Ident,
                TokenKind::Semicolon,
                TokenKind::Ident,
                TokenKind::EqEq,
                TokenKind::Ident,
            ]
        );
    }
}
