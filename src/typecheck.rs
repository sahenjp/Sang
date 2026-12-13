use crate::{ast::*, Res};
use std::collections::HashMap;
use Ty::*;
type Vars = HashMap<String, (Ty, bool)>;
type Sigs = HashMap<String, (Vec<Ty>, Ty, bool)>;
fn same(a: Ty, b: Ty) -> Res<()> {
    if a == b {
        Ok(())
    } else {
        Err(format!("expected {a:?}, got {b:?}"))
    }
}
fn insert(env: &mut Vars, n: &str, t: Ty, m: bool) -> Res<()> {
    if env.insert(n.into(), (t, m)).is_some() {
        return Err(format!("duplicate binding {n}"));
    }
    Ok(())
}
struct Checker<'a> {
    sigs: &'a Sigs,
    io: bool,
    ret: Ty,
    main: bool,
}
impl Checker<'_> {
    fn infer(&self, x: &mut Expr, v: &Vars) -> Res<Ty> {
        use Kind::*;
        x.ty = match &mut x.kind {
            Lit(_, t) => *t,
            Var(n) => v.get(n).ok_or_else(|| format!("unknown variable {n}"))?.0,
            Index(a, i) => {
                same(Int, self.infer(i, v)?)?;
                self.infer(a, v)?.element().ok_or("expected array")?
            }
            Unary(op, a) => match (op.as_str(), self.infer(a, v)?) {
                ("-", t @ (Int | Float)) => t,
                ("!", Bool) => Bool,
                _ => return Err("invalid unary operator".into()),
            },
            Binary(op, a, b) => {
                let t = self.infer(a, v)?;
                same(t, self.infer(b, v)?)?;
                match (op.as_str(), t) {
                    ("&&" | "||", Bool) => Bool,
                    ("==" | "!=", Bool | Str | Int | Float) => Bool,
                    ("<" | ">" | "<=" | ">=", Int | Float) => Bool,
                    ("+" | "-" | "*" | "/", Int | Float) | ("%", Int) => t,
                    _ => return Err(format!("invalid {op} for {t:?}")),
                }
            }
            Call(n, args) => {
                let ts = args
                    .iter_mut()
                    .map(|a| self.infer(a, v))
                    .collect::<Res<Vec<_>>>()?;
                match (n.as_str(), ts.as_slice()) {
                    ("print" | "println", [Int | Float | Bool | Str]) if self.io => Unit,
                    ("print" | "println", _) if !self.io => {
                        return Err("printing requires !io".into())
                    }
                    ("len", [Ints | Floats]) => Int,
                    ("some" | "ok", [Int]) => {
                        if n == "some" {
                            Option
                        } else {
                            Result
                        }
                    }
                    ("none", []) => Option,
                    ("err", [Str]) => Result,
                    ("is_some", [Option]) | ("is_ok", [Result]) => Bool,
                    ("unwrap_or", [Option | Result, Int]) => Int,
                    ("error_or", [Result, Str]) => Str,
                    ("buffer" | "array", _) => {
                        return Err("arrays require a direct main binding".into())
                    }
                    _ => {
                        let (params, ret, io) = self
                            .sigs
                            .get(n)
                            .ok_or_else(|| format!("unknown function or invalid arguments: {n}"))?;
                        if *io && !self.io {
                            return Err(format!("{n} requires !io"));
                        }
                        if params != &ts {
                            return Err(format!("{n} expects {params:?}, got {ts:?}"));
                        }
                        *ret
                    }
                }
            }
        };
        Ok(x.ty)
    }
    fn block(&self, b: &mut Block, mut v: Vars, top: bool) -> Res<bool> {
        let mut done = false;
        for (line, s) in b {
            if done {
                return Err(format!("line {line}: unreachable statement"));
            }
            done = self
                .statement(s, &mut v, top)
                .map_err(|e| format!("line {line}: {e}"))?;
        }
        Ok(done)
    }
    fn statement(&self, s: &mut Stmt, v: &mut Vars, top: bool) -> Res<bool> {
        use Stmt::*;
        match s {
            Bind(m, n, x) => {
                if let Kind::Call(f, args) = &mut x.kind {
                    if matches!(f.as_str(), "array" | "buffer") {
                        if !self.main || !top {
                            return Err("allocate arrays at main scope".into());
                        }
                        if f == "buffer" {
                            if args.len() != 2 {
                                return Err("expected buffer(length, value)".into());
                            }
                            same(Int, self.infer(&mut args[0], v)?)?;
                        }
                        let values = &mut args[usize::from(f == "buffer")..];
                        let t = self.infer(values.first_mut().ok_or("empty array")?, v)?;
                        for a in &mut values[1..] {
                            same(t, self.infer(a, v)?)?
                        }
                        x.ty = match t {
                            Int => Ints,
                            Float => Floats,
                            _ => return Err("expected numeric array".into()),
                        };
                        insert(v, n, x.ty, *m)?;
                        return Ok(false);
                    }
                }
                let t = self.infer(x, v)?;
                if matches!(t, Unit | Ints | Floats) {
                    return Err("cannot bind unit or alias arrays".into());
                }
                insert(v, n, t, *m)?
            }
            Set(a, x) => {
                let target = match &a.kind {
                    Kind::Index(base, _) => &base.kind,
                    k => k,
                };
                let Kind::Var(n) = target else {
                    return Err("invalid assignment".into());
                };
                if !v.get(n).is_some_and(|(_, m)| *m) {
                    return Err(format!("{n} is immutable or undefined"));
                }
                let t = self.infer(a, v)?;
                if t.element().is_some() {
                    return Err("cannot replace array".into());
                }
                same(t, self.infer(x, v)?)?
            }
            Return(x) => {
                if self.ret == Unit {
                    return Err("unexpected return value".into());
                }
                same(self.ret, self.infer(x, v)?)?;
                return Ok(true);
            }
            Eval(x) => same(Unit, self.infer(x, v)?)?,
            If(c, y, n) => {
                same(Bool, self.infer(c, v)?)?;
                let a = self.block(y, v.clone(), false)?;
                let b = self.block(n, v.clone(), false)?;
                return Ok(a && b);
            }
            While(c, b) => {
                same(Bool, self.infer(c, v)?)?;
                self.block(b, v.clone(), false)?;
            }
            For(n, a, z, b) => {
                same(Int, self.infer(a, v)?)?;
                same(Int, self.infer(z, v)?)?;
                let mut inner = v.clone();
                insert(&mut inner, n, Int, false)?;
                self.block(b, inner, false)?;
            }
        }
        Ok(false)
    }
}
pub fn check(p: &mut [Function]) -> Res<()> {
    let mut sigs = Sigs::new();
    let mut main = false;
    for f in p.iter() {
        if f.name == "main" {
            if main || !f.args.is_empty() || f.ret != Unit {
                return Err("expected one fn main():".into());
            }
            main = true;
            continue;
        }
        if f.io && f.ret != Unit {
            return Err("!io functions must return unit".into());
        }
        if matches!(
            f.name.as_str(),
            "array"
                | "buffer"
                | "print"
                | "println"
                | "len"
                | "some"
                | "none"
                | "ok"
                | "err"
                | "is_some"
                | "is_ok"
                | "unwrap_or"
                | "error_or"
        ) || f.ret.element().is_some()
            || sigs
                .insert(
                    f.name.clone(),
                    (f.args.iter().map(|a| a.1).collect(), f.ret, f.io),
                )
                .is_some()
        {
            return Err(format!("invalid or duplicate function {}", f.name));
        }
    }
    if !main {
        return Err("missing main".into());
    }
    for f in p {
        let mut v = Vars::new();
        for (n, t) in &f.args {
            insert(&mut v, n, *t, false)?
        }
        let c = Checker {
            sigs: &sigs,
            ret: f.ret,
            io: f.io,
            main: f.name == "main",
        };
        if !c.block(&mut f.body, v, true)? && f.ret != Unit {
            return Err(format!("{}: missing return", f.name));
        }
    }
    Ok(())
}
