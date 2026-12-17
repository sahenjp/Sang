use super::error::{Diagnostic, Error};
use super::hir::{self, HirProgram};
use super::mir::{self, MirProgram};
use super::syntax::{self, Cst, Parsed, Program};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// A candidate patch shadows one canonical path, including when a different
/// entry point loads it transitively. Resolve imports and report errors using
/// the original module location, never the private staging directory.
pub(super) struct Overlay {
    pub target: PathBuf,
    pub staged: PathBuf,
}

pub(super) fn read_entry(file: &str, overlay: Option<&Overlay>) -> std::io::Result<String> {
    if let Some(overlay) = overlay {
        if fs::canonicalize(file)? == overlay.target {
            return fs::read_to_string(&overlay.staged);
        }
    }
    fs::read_to_string(file)
}

pub(super) struct Project {
    pub source: String,
    pub revision: String,
    pub parsed: Parsed,
    pub hir: HirProgram,
    pub mir: MirProgram,
    pub debug_sources: Vec<DebugSource>,
    pub inputs: Vec<PathBuf>,
}

pub(super) struct DebugSource {
    pub path: PathBuf,
    pub base: usize,
    pub newlines: Vec<usize>,
}

struct Source {
    path: PathBuf,
    text: String,
    base: usize,
}

impl Source {
    fn diagnostic(&self, mut error: Error) -> Diagnostic {
        if let Some(span) = &mut error.span {
            span.start -= self.base;
            span.end -= self.base;
        }
        Diagnostic::new(&self.path.to_string_lossy(), &self.text, error)
    }

    fn parse(self) -> Result<(Module, Cst), Diagnostic> {
        let Parsed { program, cst } =
            syntax::parse_at(&self.text, self.base).map_err(|error| self.diagnostic(error))?;
        Ok((
            Module {
                source: self,
                program,
            },
            cst,
        ))
    }
}

struct Module {
    source: Source,
    program: Program,
}

/// The entry text can be a format or patch preview. Never reload it from disk.
pub(super) fn load(file: &str, text: String) -> Result<Project, Diagnostic> {
    load_for_build(file, text, false)
}

pub(super) fn load_for_build(file: &str, text: String, debug: bool) -> Result<Project, Diagnostic> {
    load_sources(file, text, debug, true, None)
}

/// A module is editable and checkable without an executable entry point.
pub(super) fn load_module(file: &str, text: String) -> Result<Project, Diagnostic> {
    load_sources(file, text, false, false, None)
}

pub(super) fn load_candidate(
    file: &str,
    text: String,
    overlay: &Overlay,
    require_main: bool,
) -> Result<Project, Diagnostic> {
    load_sources(file, text, false, require_main, Some(overlay))
}

fn load_sources(
    file: &str,
    text: String,
    debug: bool,
    require_main: bool,
    overlay: Option<&Overlay>,
) -> Result<Project, Diagnostic> {
    let (entry, cst) = Source {
        path: file.into(),
        text,
        base: 0,
    }
    .parse()?;
    let mut modules = vec![entry];
    let mut seen = HashMap::new();
    if !modules[0].program.imports.is_empty() {
        let path = fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?;
        seen.insert(path, 0);
    }

    // Each frame holds a module and its next import. Only edges back to an
    // active frame are cycles. Completed modules can be shared by any importer.
    let mut stack = vec![(0usize, 0usize)];
    while let Some((id, next)) = stack.last_mut() {
        let module = &modules[*id];
        let Some(import) = module.program.imports.get(*next) else {
            stack.pop();
            continue;
        };
        *next += 1;
        let fail = |message: String| {
            module
                .source
                .diagnostic(Error::at(message, import.span.clone()))
        };
        let path = Path::new(&import.path);
        if path.has_root() || path.extension().is_none_or(|ext| ext != "sg") {
            return Err(fail("expected a relative .sg module path".into()));
        }
        let read_error = |e| fail(format!("cannot load module \"{}\": {e}", import.path));
        let path = fs::canonicalize(module.source.path.with_file_name(path)).map_err(read_error)?;
        if let Some(&target) = seen.get(&path) {
            if let Some(start) = stack.iter().position(|&(index, _)| index == target) {
                let chain = stack[start..]
                    .iter()
                    .map(|&(index, _)| modules[index].source.path.display().to_string())
                    .chain(std::iter::once(
                        modules[target].source.path.display().to_string(),
                    ))
                    .collect::<Vec<_>>()
                    .join(" -> ");
                return Err(fail(format!("circular import: {chain}")));
            }
            continue;
        }
        let read_path = overlay
            .filter(|candidate| candidate.target == path)
            .map_or(&path, |candidate| &candidate.staged);
        let text = fs::read_to_string(read_path).map_err(read_error)?;
        let last = &modules.last().unwrap().source;
        // Reserve a distinct position for EOF in each file.
        let base = last.base + last.text.len() + 1;
        seen.insert(path.clone(), modules.len());
        let (dependency, _) = Source { path, text, base }.parse()?;
        stack.push((modules.len(), 0));
        modules.push(dependency);
    }

    let programs: Vec<_> = modules.iter().map(|module| &module.program).collect();
    let diagnose = |error: Error| {
        let offset = error.span.as_ref().map_or(0, |span| span.start);
        let index = modules.partition_point(|module| module.source.base <= offset) - 1;
        modules[index].source.diagnostic(error)
    };
    let hir = hir::lower_modules(&programs, require_main).map_err(diagnose)?;
    let mir = mir::build_with_debug(&hir, debug).map_err(diagnose)?;
    let mut debug_sources = Vec::new();
    if debug {
        for module in &modules {
            let source = &module.source;
            debug_sources.push(DebugSource {
                path: fs::canonicalize(&source.path).map_err(|e| e.to_string())?,
                base: source.base,
                newlines: source
                    .text
                    .match_indices('\n')
                    .map(|(i, _)| source.base + i)
                    .collect(),
            });
        }
    }
    let revision = super::edit::project_revision(modules.iter().map(|m| m.source.text.as_str()));
    let inputs = modules
        .iter()
        .map(|module| module.source.path.clone())
        .collect();
    let Module { source, program } = modules.swap_remove(0);
    Ok(Project {
        debug_sources,
        revision,
        source: source.text,
        parsed: Parsed { program, cst },
        hir,
        mir,
        inputs,
    })
}
