use std::fmt;
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub message: String,
    pub span: Option<Range<usize>>,
}

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            span: None,
        }
    }

    pub fn at(message: impl Into<String>, span: Range<usize>) -> Self {
        Self {
            message: message.into(),
            span: Some(span),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub fn line_col(source: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(source.len());
    let mut line = 1usize;
    let mut column = 1usize;
    for ch in source[..offset].chars() {
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

pub fn render(error: &Error, source: &str, file: &str) -> String {
    Diagnostic::new(file, source, error.clone()).to_string()
}

/// A compiler error resolved to a single file before its source is discarded.
#[derive(Debug)]
pub(super) struct Diagnostic {
    file: String,
    error: Error,
    position: Option<(usize, usize)>,
}

impl Diagnostic {
    pub fn new(file: &str, source: &str, error: Error) -> Self {
        let position = error.span.as_ref().map(|span| line_col(source, span.start));
        Self {
            file: file.to_owned(),
            error,
            position,
        }
    }

    pub fn json_fields(&self, fallback_file: &str) -> String {
        use super::json::escape;
        let file = if self.file.is_empty() {
            fallback_file
        } else {
            &self.file
        };
        let (line, col) = self.position.unwrap_or((1, 1));
        let span = self.error.span.clone().unwrap_or(0..0);
        format!(
            r#""severity":"error","message":"{}","file":"{}","line":{line},"col":{col},"span":[{},{}]"#,
            escape(&self.error.message),
            escape(file),
            span.start,
            span.end
        )
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.file.is_empty() {
            write!(f, "{}", self.file)?;
            if let Some((line, col)) = self.position {
                write!(f, ":{line}:{col}")?;
            }
            write!(f, ": ")?;
        }
        self.error.fmt(f)
    }
}

impl From<String> for Diagnostic {
    fn from(message: String) -> Self {
        Self::new("", "", Error::new(message))
    }
}

impl From<&str> for Diagnostic {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}
