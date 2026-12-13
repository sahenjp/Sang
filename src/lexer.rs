use crate::Res;
#[derive(Debug)]
pub struct Line {
    pub number: usize,
    pub indent: usize,
    pub tokens: Vec<String>,
}
pub fn lex(src: &str) -> Res<Vec<Line>> {
    let mut out = vec![];
    for (idx, line) in src.lines().enumerate() {
        let number = idx + 1;
        let mut s = line.trim_start_matches(' ');
        let indent = line.len() - s.len();
        let mut tokens = vec![];
        while !s.is_empty() && !s.starts_with('#') {
            let mut n = 1;
            let b = s.as_bytes();
            match b[0] {
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                    while n < b.len() && (b[n].is_ascii_alphanumeric() || b[n] == b'_') {
                        n += 1
                    }
                }
                b'0'..=b'9' => {
                    while n < b.len() && b[n].is_ascii_digit() {
                        n += 1
                    }
                    if b.get(n) == Some(&b'.') && b.get(n + 1).is_some_and(u8::is_ascii_digit) {
                        n += 1;
                        while n < b.len() && b[n].is_ascii_digit() {
                            n += 1
                        }
                    }
                }
                b'"' => {
                    while n < b.len() && b[n] != b'"' {
                        if b[n] == b'\\' {
                            n += 1;
                            if !matches!(b.get(n), Some(b'n' | b't' | b'"' | b'\\')) {
                                return Err(format!("line {number}: invalid escape"));
                            }
                        }
                        if b[n] == 0 {
                            return Err(format!("line {number}: NUL in string"));
                        }
                        n += 1
                    }
                    if n == b.len() {
                        return Err(format!("line {number}: unclosed string"));
                    }
                    n += 1
                }
                _ if matches!(
                    s.get(..2),
                    Some("->" | ".." | "|>" | "==" | "!=" | "<=" | ">=" | "&&" | "||")
                ) =>
                {
                    n = 2
                }
                c if b"+-*/%()[],:!=<>".contains(&c) => (),
                _ => return Err(format!("line {number}: unexpected character")),
            }
            if tokens.len() >= 128 || indent > 128 {
                return Err(format!("line {number}: statement too complex"));
            }
            tokens.push(s[..n].to_owned());
            s = s[n..].trim_start_matches(' ');
        }
        if !tokens.is_empty() {
            out.push(Line {
                number,
                indent,
                tokens,
            })
        }
    }
    Ok(out)
}
