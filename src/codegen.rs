use crate::ast::*;
use std::fmt::Write;
use Ty::*;
fn ty(t: Ty) -> &'static str {
    match t {
        Int => "int64_t",
        Float => "double",
        Bool => "bool",
        Str => "const char *",
        Unit => "void",
        Ints => "int64_t",
        Floats => "double",
        Option | Result => "tagged",
        Param(_) | SliceParam(_) => unreachable!("unresolved generic type"),
    }
}
fn name(x: &Expr) -> &str {
    let Kind::Var(n) = &x.kind else {
        unreachable!()
    };
    n
}
fn expr(x: &Expr) -> String {
    use Kind::*;
    match &x.kind {
        Lit(v, Int) => format!("{v}LL"),
        Lit(v, Str) => v.replace('?', "\\?"),
        Lit(v, _) => v.clone(),
        Var(n) => format!("v_{n}"),
        Index(a, i) => format!("v_{}[idx({},size_{})]", name(a), expr(i), name(a)),
        Unary(op, a) => format!("({op}({}))", expr(a)),
        Binary(op, a, b) => {
            let (l, r) = (expr(a), expr(b));
            if a.ty == Str {
                format!("(strcmp({l},{r}) {op} 0)")
            } else if a.ty == Int && matches!(op.as_str(), "/" | "%") {
                format!("divide({l},{r},{})", op == "%")
            } else {
                format!("({l} {op} {r})")
            }
        }
        Call(n, args) => {
            let arg = || expr(&args[0]);
            match n.as_str() {
                "len" => format!("size_{}", name(&args[0])),
                "print" | "println" => {
                    let (fmt, val) = match args[0].ty {
                        Int => ("%lld", format!("(long long)({})", arg())),
                        Float => ("%.17g", arg()),
                        Bool => ("%s", format!("({} ? \"true\" : \"false\")", arg())),
                        Str => ("%s", arg()),
                        _ => unreachable!(),
                    };
                    format!(
                        "printf(\"{fmt}{}\",{val})",
                        if n == "println" { "\\n" } else { "" }
                    )
                }
                "some" | "ok" => format!("((tagged){{true,{},NULL}})", arg()),
                "none" => "((tagged){false,0,NULL})".into(),
                "err" => format!("((tagged){{false,0,{}}})", arg()),
                "is_some" | "is_ok" => format!("({}).valid", arg()),
                "unwrap_or" | "error_or" => format!(
                    "{}({},{})",
                    if n == "unwrap_or" {
                        "unwrap"
                    } else {
                        "error_or"
                    },
                    arg(),
                    expr(&args[1])
                ),
                _ => format!(
                    "f_{n}({})",
                    args.iter()
                        .map(|a| if a.ty.element().is_some() {
                            format!("{},size_{}", expr(a), name(a))
                        } else {
                            expr(a)
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                ),
            }
        }
    }
}
// A store to a[i] with a scalar-only RHS cannot observe another iteration.
fn independent_stores(index: &str, body: &Block) -> bool {
    fn scalar(x: &Expr) -> bool {
        match &x.kind {
            Kind::Lit(..) | Kind::Var(_) => true,
            Kind::Unary(_, a) => scalar(a),
            Kind::Binary(_, a, b) => scalar(a) && scalar(b),
            _ => false,
        }
    }
    body.iter().all(|(_, s)| {
        let Stmt::Set(dst, src) = s else { return false };
        matches!(&dst.kind, Kind::Index(_, i) if matches!(&i.kind, Kind::Var(n) if n == index))
            && scalar(src)
    })
}
fn block(b: &[(usize, Stmt)], out: &mut String) {
    use Stmt::*;
    for (line, s) in b {
        match s {
            Bind(_, n, x) if x.ty.element().is_some() => {
                let t = ty(x.ty);
                if let Kind::Var(source) = &x.kind {
                    writeln!(
                        out,
                        "int64_t size_{n}=size_{source}; {t} *v_{n}=v_{source};"
                    )
                    .unwrap();
                    continue;
                }
                let Kind::Call(f, args) = &x.kind else {
                    unreachable!()
                };
                if matches!(f.as_str(), "borrow" | "slice") {
                    let source = name(&args[0]);
                    let (start, end) = if f == "slice" {
                        (expr(&args[1]), expr(&args[2]))
                    } else {
                        ("0".into(), format!("size_{source}"))
                    };
                    writeln!(out, "int64_t start_{n}={start}, stop_{n}={end};").unwrap();
                    writeln!(
                        out,
                        "int64_t size_{n}=slice_len(start_{n},stop_{n},size_{source});"
                    )
                    .unwrap();
                    writeln!(out, "const {t} *v_{n}=v_{source}+start_{n};").unwrap();
                    continue;
                }
                let len = if f == "buffer" {
                    expr(&args[0])
                } else {
                    args.len().to_string()
                };

                let zero = f == "buffer" && matches!(&args[1].kind, Kind::Lit(v, Int) if v == "0");
                writeln!(
                    out,
                    "int64_t size_{n}={len}; {t} *restrict v_{n}=allocate(size_{n},sizeof({t}),{zero});"
                )
                .unwrap();
                if zero {
                    continue;
                }
                if f == "buffer" {
                    writeln!(
                        out,
                        "{t} init_{n}={}; for(int64_t j=0;j<size_{n};++j) v_{n}[j]=init_{n};",
                        expr(&args[1])
                    )
                    .unwrap()
                } else {
                    for (i, a) in args.iter().enumerate() {
                        writeln!(out, "v_{n}[{i}]={};", expr(a)).unwrap()
                    }
                }
            }
            Bind(_, n, x) => writeln!(out, "{} v_{n}={};", ty(x.ty), expr(x)).unwrap(),
            Return(x) => writeln!(out, "return {};", expr(x)).unwrap(),
            Eval(x) => writeln!(out, "{};", expr(x)).unwrap(),
            Set(a, x) => writeln!(out, "{}={};", expr(a), expr(x)).unwrap(),
            If(c, y, n) => {
                writeln!(out, "if({}){{", expr(c)).unwrap();
                block(y, out);
                out.push_str("}else{\n");
                block(n, out);
                out.push_str("}\n")
            }
            While(c, b) => {
                writeln!(out, "while({}){{", expr(c)).unwrap();
                block(b, out);
                out.push_str("}\n")
            }
            For(n, a, z, b) => {
                if independent_stores(n, b) {
                    out.push_str(
                        "#if defined(__GNUC__) && !defined(__clang__)\n#pragma GCC ivdep\n#endif\n",
                    );
                }
                writeln!(
                    out,
                    "for(int64_t v_{n}={},end_{line}={};v_{n}<end_{line};++v_{n}){{",
                    expr(a),
                    expr(z)
                )
                .unwrap();
                block(b, out);
                out.push_str("}\n")
            }
        }
    }
}
fn signature(f: &Function) -> String {
    if f.name == "main" {
        return "int main(void)".into();
    }
    let args = if f.args.is_empty() {
        "void".into()
    } else {
        f.args
            .iter()
            .map(|(n, t)| {
                if t.element().is_some() {
                    format!("const {} *restrict v_{n},int64_t size_{n}", ty(*t))
                } else {
                    format!("{} v_{n}", ty(*t))
                }
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    format!("static inline {} f_{}({args})", ty(f.ret), f.name)
}
// For a pure unary integer function with a branching recursive tail expression,
// cache small arguments. Only publish completed calls. Other keys bypass the cache.
fn memoized_tail(f: &Function) -> std::option::Option<(&str, &Expr)> {
    let [(arg, Int)] = f.args.as_slice() else {
        return None;
    };
    if f.io || f.ret != Int {
        return None;
    }
    let (_, Stmt::Return(x)) = f.body.last()? else {
        return None;
    };
    let Kind::Binary(_, a, b) = &x.kind else {
        return None;
    };
    let rec = |a: &Expr| matches!(&a.kind, Kind::Call(n, _) if n == &f.name);
    (rec(a) && rec(b)).then_some((arg, x))
}
pub fn generate(p: &[Function]) -> String {
    let mut out = include_str!("runtime.h").to_string();
    for f in p {
        writeln!(out, "{};", signature(f)).unwrap()
    }
    for f in p {
        writeln!(out, "{}{{", signature(f)).unwrap();
        if let Some((arg, tail)) = memoized_tail(f) {
            out.push_str("static int64_t cache[256]; static bool valid[256];\n");
            writeln!(out, "uint64_t key=(uint64_t)v_{arg};").unwrap();
            out.push_str("if(key<256 && valid[key]) return cache[key];\n");
            block(&f.body[..f.body.len() - 1], &mut out);
            writeln!(out, "int64_t result={};", expr(tail)).unwrap();
            out.push_str("if(key<256) {cache[key]=result; valid[key]=true;}\nreturn result;\n");
        } else {
            block(&f.body, &mut out);
        }
        if f.name == "main" {
            for (_, s) in &f.body {
                if let Stmt::Bind(_, n, x) = s {
                    if matches!(&x.kind, Kind::Call(f, _) if matches!(f.as_str(), "buffer" | "array"))
                    {
                        writeln!(out, "free(v_{n});").unwrap()
                    }
                }
            }
            out.push_str("return 0;\n")
        }
        out.push_str("}\n")
    }
    out
}
