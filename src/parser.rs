use crate::{ast::*, lexer::Line, Res};
use std::collections::VecDeque;
struct Tokens(VecDeque<String>);
impl Tokens {
    fn peek(&self) -> &str {
        self.0.front().map(String::as_str).unwrap_or("")
    }
    fn next(&mut self) -> Res<String> {
        self.0.pop_front().ok_or("unexpected end of line".into())
    }
    fn eat(&mut self, s: &str) -> bool {
        if self.peek() == s {
            self.0.pop_front();
            true
        } else {
            false
        }
    }
    fn need(&mut self, s: &str) -> Res<()> {
        if self.eat(s) {
            Ok(())
        } else {
            Err(format!("expected {s}, found {}", self.peek()))
        }
    }
    fn end(&self) -> Res<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(format!("unexpected {}", self.peek()))
        }
    }
    fn id(&mut self) -> Res<String> {
        let s = self.next()?;
        if !matches!(s.as_bytes()[0],b'a'..=b'z'|b'A'..=b'Z'|b'_')
            || matches!(
                s.as_str(),
                "fn" | "if"
                    | "else"
                    | "for"
                    | "in"
                    | "while"
                    | "return"
                    | "true"
                    | "false"
                    | "let"
                    | "mut"
            )
        {
            Err(format!("invalid name {s}"))
        } else {
            Ok(s)
        }
    }
    fn ty(&mut self, params: &[String]) -> Res<Ty> {
        Ok(match self.next()?.as_str() {
            "i64" => Ty::Int,
            "f64" => Ty::Float,
            "bool" => Ty::Bool,
            "str" => Ty::Str,
            "[" => {
                let t = match self.next()?.as_str() {
                    "i64" => Ty::Ints,
                    "f64" => Ty::Floats,
                    s => Ty::SliceParam(
                        params
                            .iter()
                            .position(|p| p == s)
                            .ok_or("expected numeric element")?,
                    ),
                };
                self.need("]")?;
                t
            }
            "Option" => {
                self.need("<")?;
                self.need("i64")?;
                self.need(">")?;
                Ty::Option
            }
            "Result" => {
                self.need("<")?;
                self.need("i64")?;
                self.need(",")?;
                self.need("str")?;
                self.need(">")?;
                Ty::Result
            }
            s => Ty::Param(
                params
                    .iter()
                    .position(|p| p == s)
                    .ok_or_else(|| format!("unknown type {s}"))?,
            ),
        })
    }
    fn args(&mut self, mut args: Vec<Expr>, close: &str) -> Res<Vec<Expr>> {
        if !self.eat(close) {
            loop {
                args.push(self.expr(0)?);
                if self.eat(close) {
                    break;
                }
                self.need(",")?
            }
        }
        Ok(args)
    }
    fn expr(&mut self, min: u8) -> Res<Expr> {
        use Kind::*;
        let mut x = match self.peek() {
            "(" => {
                self.next()?;
                let e = self.expr(0)?;
                self.need(")")?;
                e
            }
            "-" | "!" => Unary(self.next()?, Box::new(self.expr(8)?)).expr(),
            "[" => {
                self.next()?;
                Call("array".into(), self.args(vec![], "]")?).expr()
            }
            "true" | "false" => Lit(self.next()?, Ty::Bool).expr(),
            s if s.starts_with('"') => Lit(self.next()?, Ty::Str).expr(),
            s if s.starts_with(|c: char| c.is_ascii_digit()) => {
                if s.contains('.') {
                    if !s.parse::<f64>().is_ok_and(f64::is_finite) {
                        return Err("invalid float".into());
                    }
                    Lit(self.next()?, Ty::Float).expr()
                } else {
                    Lit(
                        self.next()?
                            .parse::<i64>()
                            .map_err(|_| "integer overflow")?
                            .to_string(),
                        Ty::Int,
                    )
                    .expr()
                }
            }
            _ => {
                let name = self.id()?;
                if self.eat("(") {
                    Call(name, self.args(vec![], ")")?).expr()
                } else {
                    Var(name).expr()
                }
            }
        };
        loop {
            if self.eat("[") {
                let i = self.expr(0)?;
                self.need("]")?;
                x = Index(Box::new(x), Box::new(i)).expr();
                continue;
            }
            let prec = match self.peek() {
                "|>" => 1,
                "||" => 2,
                "&&" => 3,
                "==" | "!=" => 4,
                "<" | ">" | "<=" | ">=" => 5,
                "+" | "-" => 6,
                "*" | "/" | "%" => 7,
                _ => break,
            };
            if prec < min {
                break;
            }
            let op = self.next()?;
            x = if op == "|>" {
                let f = self.id()?;
                let args = if self.eat("(") {
                    self.args(vec![x], ")")?
                } else {
                    vec![x]
                };
                Call(f, args).expr()
            } else {
                Binary(op, Box::new(x), Box::new(self.expr(prec + 1)?)).expr()
            }
        }
        Ok(x)
    }
}
type Lines = VecDeque<Line>;
fn block(lines: &mut Lines, parent: usize, t: &mut Tokens) -> Res<Block> {
    t.need(":")?;
    t.end()?;
    let indent = lines
        .front()
        .filter(|l| l.indent > parent)
        .ok_or("expected indented block")?
        .indent;
    let mut body = vec![];
    while let Some(l) = lines.front() {
        if l.indent < indent {
            break;
        }
        if l.indent != indent {
            return Err(format!("line {}: inconsistent indentation", l.number));
        }
        let l = lines.pop_front().unwrap();
        let mut t = Tokens(l.tokens.into());
        let stmt = statement(lines, indent, &mut t)
            .and_then(|s| {
                t.end()?;
                Ok(s)
            })
            .map_err(|e| format!("line {}: {e}", l.number))?;
        body.push((l.number, stmt))
    }
    Ok(body)
}
fn statement(lines: &mut Lines, i: usize, t: &mut Tokens) -> Res<Stmt> {
    use Stmt::*;
    Ok(match t.peek() {
        "let" | "mut" => {
            let m = t.next()? == "mut";
            let n = t.id()?;
            t.need("=")?;
            Bind(m, n, t.expr(0)?)
        }
        "return" => {
            t.next()?;
            Return(t.expr(0)?)
        }
        "while" => {
            t.next()?;
            While(t.expr(0)?, block(lines, i, t)?)
        }
        "for" => {
            t.next()?;
            let n = t.id()?;
            t.need("in")?;
            let a = t.expr(0)?;
            t.need("..")?;
            For(n, a, t.expr(0)?, block(lines, i, t)?)
        }
        "if" => {
            t.next()?;
            let c = t.expr(0)?;
            let yes = block(lines, i, t)?;
            let no = if lines
                .front()
                .is_some_and(|l| l.indent == i && l.tokens[0] == "else")
            {
                let mut e = Tokens(lines.pop_front().unwrap().tokens.into());
                e.next()?;
                block(lines, i, &mut e)?
            } else {
                vec![]
            };
            If(c, yes, no)
        }
        _ => {
            let x = t.expr(0)?;
            if t.eat("=") {
                Set(x, t.expr(0)?)
            } else {
                Eval(x)
            }
        }
    })
}
pub fn parse(input: Vec<Line>) -> Res<Vec<Function>> {
    let mut lines: Lines = input.into();
    let mut out = vec![];
    while let Some(l) = lines.pop_front() {
        let mut t = Tokens(l.tokens.into());
        let f = (|| -> Res<Function> {
            if l.indent != 0 {
                return Err("unexpected indentation".into());
            }
            t.need("fn")?;
            let name = t.id()?;
            let mut params = vec![];
            if t.eat("<") {
                loop {
                    let param = t.id()?;
                    if matches!(
                        param.as_str(),
                        "i64" | "f64" | "bool" | "str" | "Option" | "Result"
                    ) || params.contains(&param)
                    {
                        return Err(format!("invalid type parameter {param}"));
                    }
                    params.push(param);
                    if t.eat(">") {
                        break;
                    }
                    t.need(",")?;
                }
            }
            t.need("(")?;
            let mut args = vec![];
            if !t.eat(")") {
                loop {
                    args.push((t.id()?, t.ty(&params)?));
                    if t.eat(")") {
                        break;
                    }
                    t.need(",")?
                }
            }
            let ret = if t.eat("->") {
                t.ty(&params)?
            } else {
                Ty::Unit
            };
            let io = if t.eat("!") {
                t.need("io")?;
                true
            } else {
                name == "main"
            };
            Ok(Function {
                line: l.number,
                params,
                name,
                args,
                ret,
                io,
                body: block(&mut lines, 0, &mut t)?,
            })
        })()
        .map_err(|e| format!("line {}: {e}", l.number))?;
        out.push(f)
    }
    Ok(out)
}
