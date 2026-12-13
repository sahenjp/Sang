use crate::{
    ast::{Function, Ty, Ty::*},
    Res,
};
use std::collections::{HashMap, HashSet};

/// Calls enqueue concrete copies. Mark a copy seen before checking its body
/// so recursive calls resolve to the same C function.
#[derive(Default)]
pub(crate) struct Functions {
    templates: HashMap<String, Function>,
    seen: HashSet<String>,
    pub pending: Vec<Function>,
}

impl Functions {
    pub fn register(&mut self, mut f: Function) -> Res<()> {
        let mut names = HashSet::new();
        for (name, _) in &f.args {
            if !names.insert(name) {
                return Err(format!("duplicate binding {name}"));
            }
        }
        for (i, param) in f.params.iter().enumerate() {
            if !f
                .args
                .iter()
                .any(|(_, t)| *t == Param(i) || *t == SliceParam(i))
            {
                return Err(format!("cannot infer {param} from arguments"));
            }
        }
        if f.params.is_empty() {
            // Keep just the signature here. Concrete bodies need no template.
            let body = std::mem::take(&mut f.body);
            self.pending.push(Function { body, ..f.clone() });
        }
        if self.templates.insert(f.name.clone(), f).is_some() {
            return Err("duplicate function".into());
        }
        Ok(())
    }

    pub fn resolve(&mut self, name: &mut String, actual: &[Ty], io: bool) -> Res<Ty> {
        let f = self
            .templates
            .get(name)
            .filter(|_| name != "main")
            .ok_or_else(|| format!("unknown function or invalid arguments: {name}"))?;
        if f.io && !io {
            return Err(format!("{name} requires !io"));
        }
        if actual.len() != f.args.len() {
            return Err(format!(
                "{name} expects {} arguments, got {}",
                f.args.len(),
                actual.len()
            ));
        }
        let mut types = vec![Unit; f.params.len()];
        for ((_, expected), &got) in f.args.iter().zip(actual) {
            let (i, concrete) = match *expected {
                Param(i) if got != Unit && got.element().is_none() => (i, got),
                SliceParam(i) => (i, got.element().ok_or("expected numeric slice")?),
                t if t == got => continue,
                t => return Err(format!("{name} expects {t:?}, got {got:?}")),
            };
            if types[i] != Unit && types[i] != concrete {
                return Err(format!("conflicting types for {}", f.params[i]));
            }
            types[i] = concrete;
        }
        if types.is_empty() {
            return Ok(f.ret);
        }
        let ret = match f.ret {
            Param(i) => types[i],
            t => t,
        };
        let mut symbol = format!("sang_mono_{}_{name}", name.len());
        for t in types {
            symbol.push_str(&format!("_{t:?}"));
        }
        if self.seen.insert(symbol.clone()) {
            if self.seen.len() > 4096 {
                return Err("too many generic specializations".into());
            }
            let mut instance = f.clone();
            instance.name = symbol.clone();
            instance.params.clear();
            instance.ret = ret;
            for ((_, t), &arg) in instance.args.iter_mut().zip(actual) {
                *t = arg;
            }
            self.pending.push(instance);
        }
        *name = symbol;
        Ok(ret)
    }
}
