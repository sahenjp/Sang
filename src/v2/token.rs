use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Whitespace,
    Comment,
    Ident,
    Int,
    Quoted,
    Fn,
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
    In,
    If,
    Else,
    True,
    False,
    I64Ty,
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
    FatArrow,
    Eq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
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
        "in" => TokenKind::In,
        "if" => TokenKind::If,
        "else" => TokenKind::Else,
        "true" => TokenKind::True,
        "false" => TokenKind::False,
        "i64" => TokenKind::I64Ty,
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
        } else if first == '"' {
            let mut kind = TokenKind::Unknown;
            for ch in rest[1..].chars() {
                if matches!(ch, '\r' | '\n') {
                    break;
                }
                end += ch.len_utf8();
                if ch == '"' {
                    kind = TokenKind::Quoted;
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
            while end < source.len() {
                let Some(ch) = source[end..].chars().next() else {
                    break;
                };
                if !ch.is_ascii_digit() {
                    break;
                }
                end += ch.len_utf8();
            }
            TokenKind::Int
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
                '+' => TokenKind::Plus,
                '-' => TokenKind::Minus,
                '*' => TokenKind::Star,
                '/' => TokenKind::Slash,
                '%' => TokenKind::Percent,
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
}
