use crate::specialize::Functions;
use crate::{ast::*, Res};
use std::collections::HashMap;
use Ty::*;
#[derive(Clone)]
enum Access {
    Local,
    View(String),
    Moved,
}
#[derive(Clone)]
struct Binding {
    ty: Ty,
    mutable: bool,
    access: Access,
}
type Vars = HashMap<String, Binding>;
fn lookup<'a>(v: &'a Vars, name: &str) -> Res<&'a Binding> {
    let b = v
        .get(name)
        .ok_or_else(|| format!("unknown variable {name}"))?;
    if matches!(b.access, Access::Moved) {
        return Err(format!("use after move: {name}"));
    }
    Ok(b)
}
fn unborrowed(v: &Vars, name: &str) -> Res<()> {
    if v.values()
        .any(|b| matches!(&b.access, Access::View(root) if root == name))
    {
        return Err(format!("{name} is borrowed"));
    }
    Ok(())
}
fn same(a: Ty, b: Ty) -> Res<()> {
    if a == b {
        Ok(())
    } else {
        Err(format!("expected {a:?}, got {b:?}"))
    }
}
fn insert(env: &mut Vars, n: &str, t: Ty, m: bool) -> Res<()> {
    if env
        .insert(
            n.into(),
            Binding {
                ty: t,
                mutable: m,
                access: Access::Local,
            },
        )
        .is_some()
    {
        return Err(format!("duplicate binding {n}"));
    }
    Ok(())
}
struct Checker<'a> {
    functions: &'a mut Functions,
    io: bool,
    ret: Ty,
    main: bool,
}
impl Checker<'_> {
    fn infer(&mut self, x: &mut Expr, v: &Vars) -> Res<Ty> {
        use Kind::*;
        x.ty = match &mut x.kind {
            Lit(_, t) => *t,
            Var(n) => lookup(v, n)?.ty,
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
                    _ => self.functions.resolve(n, &ts, self.io)?,
                }
            }
        };
        Ok(x.ty)
    }
    fn block(&mut self, b: &mut Block, v: &mut Vars, top: bool) -> Res<bool> {
        let mut done = false;
        for (line, s) in b {
            if done {
                return Err(format!("line {line}: unreachable statement"));
            }
            done = self
                .statement(s, v, top)
                .map_err(|e| format!("line {line}: {e}"))?;
        }
        Ok(done)
    }
    fn statement(&mut self, s: &mut Stmt, v: &mut Vars, top: bool) -> Res<bool> {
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
                    if matches!(f.as_str(), "borrow" | "slice") {
                        let expected = if f == "borrow" { 1 } else { 3 };
                        if *m || args.len() != expected {
                            return Err(
                                "expected let view = borrow(array) or slice(array, start, end)"
                                    .into(),
                            );
                        }
                        x.ty = self.infer(&mut args[0], v)?;
                        let Kind::Var(source) = &args[0].kind else {
                            return Err("expected array binding".into());
                        };
                        if x.ty.element().is_none() {
                            return Err("expected array binding".into());
                        }
                        let root = match &lookup(v, source)?.access {
                            Access::View(root) => root.clone(),
                            _ => source.clone(),
                        };
                        for bound in &mut args[1..] {
                            same(Int, self.infer(bound, v)?)?;
                        }
                        insert(v, n, x.ty, false)?;
                        v.get_mut(n).unwrap().access = Access::View(root);
                        return Ok(false);
                    }
                }
                let t = self.infer(x, v)?;
                if t == Unit {
                    return Err("cannot bind unit".into());
                }
                if t.element().is_some() {
                    let Kind::Var(source) = &x.kind else {
                        return Err("expected array binding".into());
                    };
                    if matches!(lookup(v, source)?.access, Access::View(_)) {
                        return Err("cannot move a borrowed slice".into());
                    }
                    unborrowed(v, source)?;
                    v.get_mut(source).unwrap().access = Access::Moved;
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
                if !lookup(v, n)?.mutable {
                    return Err(format!("{n} is immutable or undefined"));
                }
                unborrowed(v, n)?;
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
                let (mut yes, mut no) = (v.clone(), v.clone());
                let a = self.block(y, &mut yes, false)?;
                let b = self.block(n, &mut no, false)?;
                for (name, binding) in v {
                    if (!a && matches!(yes[name].access, Access::Moved))
                        || (!b && matches!(no[name].access, Access::Moved))
                    {
                        binding.access = Access::Moved;
                    }
                }
                return Ok(a && b);
            }
            While(c, b) => {
                same(Bool, self.infer(c, v)?)?;
                self.loop_body(b, v, v.clone())?;
            }
            For(n, a, z, b) => {
                same(Int, self.infer(a, v)?)?;
                same(Int, self.infer(z, v)?)?;
                let mut inner = v.clone();
                insert(&mut inner, n, Int, false)?;
                self.loop_body(b, v, inner)?;
            }
        }
        Ok(false)
    }
    fn loop_body(&mut self, body: &mut Block, outer: &Vars, mut inner: Vars) -> Res<()> {
        if !self.block(body, &mut inner, false)? {
            for (name, binding) in outer {
                if !matches!(binding.access, Access::Moved)
                    && matches!(inner[name].access, Access::Moved)
                {
                    return Err(format!("cannot move {name} in a loop"));
                }
            }
        }
        Ok(())
    }
}
pub fn check(p: &mut Vec<Function>) -> Res<()> {
    let mut functions = Functions::default();
    let mut main = false;
    for f in p.drain(..) {
        let line = f.line;
        if f.name == "main" {
            if main || !f.args.is_empty() || f.ret != Unit || !f.params.is_empty() {
                return Err(format!("line {line}: expected one fn main():"));
            }
            main = true;
        }
        if f.io && f.ret != Unit {
            return Err(format!("line {line}: !io functions must return unit"));
        }
        if matches!(
            f.name.as_str(),
            "array"
                | "buffer"
                | "borrow"
                | "slice"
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
        ) || f.name.starts_with("sang_mono_")
            || f.ret.element().is_some()
            || matches!(f.ret, SliceParam(_))
        {
            return Err(format!("line {line}: invalid function {}", f.name));
        }
        functions
            .register(f)
            .map_err(|e| format!("line {line}: {e}"))?;
    }
    if !main {
        return Err("missing main".into());
    }
    while let Some(mut f) = functions.pending.pop() {
        let mut v = Vars::new();
        for (n, t) in &f.args {
            insert(&mut v, n, *t, false)?;
            if t.element().is_some() {
                v.get_mut(n).unwrap().access = Access::View(n.clone());
            }
        }
        let mut c = Checker {
            functions: &mut functions,
            ret: f.ret,
            io: f.io,
            main: f.name == "main",
        };
        if !c.block(&mut f.body, &mut v, true)? && f.ret != Unit {
            return Err(format!("line {}: {}: missing return", f.line, f.name));
        }
        p.push(f);
    }
    Ok(())
}
