use super::edit;
use super::error::{render, Error, Result};
use super::hir::{self, HirProgram};
use super::jit;
use super::mir::{self, MirProgram};
use super::syntax::{self, Parsed};
use std::fs;

pub const USAGE: &str =
    "usage: sangc v2 run FILE | check FILE | fmt FILE | inspect FILE | patch FILE ID REV EXPR";

pub struct Analysis {
    pub parsed: Parsed,
    pub hir: HirProgram,
    pub mir: MirProgram,
}

pub fn analyze(source: &str) -> Result<Analysis> {
    if source.len() > 1024 * 1024 {
        return Err(Error::new("input exceeds 1 MiB limit"));
    }
    let parsed = syntax::parse(source)?;
    let hir = hir::lower(&parsed.program)?;
    let mir = mir::build(&hir)?;
    Ok(Analysis { parsed, hir, mir })
}

fn load(file: &str) -> std::result::Result<String, String> {
    fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))
}

fn analyze_file(file: &str) -> std::result::Result<(String, Analysis), String> {
    let source = load(file)?;
    let analysis = analyze(&source).map_err(|e| render(&e, &source, file))?;
    Ok((source, analysis))
}

pub fn run(args: &[String]) -> std::result::Result<i32, String> {
    match args {
        [command, file] if command == "run" => {
            let (_, analysis) = analyze_file(file)?;
            let value =
                jit::execute(&analysis.mir).map_err(|e| format!("{file}: {}", e.message))?;
            println!("{value}");
            Ok(0)
        }
        [command, file] if command == "check" => {
            let (_, analysis) = analyze_file(file)?;
            jit::compile_check(&analysis.mir).map_err(|e| format!("{file}: {}", e.message))?;
            Ok(0)
        }
        [command, file] if command == "fmt" => {
            let (_, analysis) = analyze_file(file)?;
            print!("{}", super::format::format(&analysis.parsed));
            Ok(0)
        }
        [command, file] if command == "inspect" => {
            let (source, analysis) = analyze_file(file)?;
            print!(
                "{}",
                edit::inspect(&analysis.hir, &source, &analysis.parsed.cst)
            );
            Ok(0)
        }
        [command, file, id, expected_revision, replacement] if command == "patch" => {
            let (source, analysis) = analyze_file(file)?;
            let candidate = edit::patch_preview(
                &source,
                id,
                expected_revision,
                replacement,
                &analysis.hir,
                |candidate| {
                    let analysis = analyze(candidate).map_err(|mut error| {
                        error.span = None;
                        error
                    })?;
                    jit::compile_check(&analysis.mir)
                },
            )
            .map_err(|e| render(&e, &source, file))?;
            print!("{candidate}");
            Ok(0)
        }
        _ => Err(USAGE.into()),
    }
}
