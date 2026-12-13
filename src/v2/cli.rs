use super::aot;
use super::edit;
use super::error::{render, Error, Result};
use super::hir::{self, HirProgram};
use super::jit;
use super::mir::{self, MirProgram};
use super::syntax::{self, Parsed};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::{SystemTime, UNIX_EPOCH};

pub const USAGE: &str = "usage: sangc v2 run FILE [-- PROGRAM_ARGS...] | check FILE | build FILE -o OUTPUT | fmt FILE | inspect FILE | patch FILE ID REV EXPR";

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

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn canonical_output(path: &Path) -> Option<PathBuf> {
    if let Ok(path) = fs::canonicalize(path) {
        return Some(path);
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path.file_name()?;
    let parent = fs::canonicalize(parent).ok()?;
    Some(parent.join(name))
}

fn output_overwrites_source(file: &str, output: &Path) -> bool {
    let Ok(source) = fs::canonicalize(file) else {
        return false;
    };
    canonical_output(output).is_some_and(|output| output == source)
}

fn build(file: &str, output: &str) -> std::result::Result<i32, String> {
    let (_, analysis) = analyze_file(file)?;
    let output = PathBuf::from(output);
    if output.as_os_str().is_empty() {
        return Err("output path is empty".into());
    }
    if output_overwrites_source(file, &output) {
        return Err("output would overwrite source".into());
    }
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("sangc-v2-{}-{unique}", process::id()));
    fs::create_dir(&dir).map_err(|e| e.to_string())?;
    let temp = Temp(dir);
    let c_file = temp.0.join("main.c");
    fs::write(&c_file, aot::generate_c(&analysis.hir)).map_err(|e| e.to_string())?;
    let status = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args([
            "-std=c11",
            "-O3",
            "-march=native",
            "-flto",
            "-funroll-loops",
            "-fwrapv",
        ])
        .arg(&c_file)
        .arg("-o")
        .arg(&output)
        .status()
        .map_err(|e| format!("C compiler: {e}"))?;
    if !status.success() {
        return Err("C compilation failed".into());
    }
    Ok(0)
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
        [command, file, separator, program_args @ ..] if command == "run" && separator == "--" => {
            let (_, analysis) = analyze_file(file)?;
            let value = jit::execute_with_args(&analysis.mir, program_args)
                .map_err(|e| format!("{file}: {}", e.message))?;
            println!("{value}");
            Ok(0)
        }
        [command, file] if command == "check" => {
            let (_, analysis) = analyze_file(file)?;
            jit::compile_check(&analysis.mir).map_err(|e| format!("{file}: {}", e.message))?;
            Ok(0)
        }
        [command, file, output_flag, output] if command == "build" && output_flag == "-o" => {
            build(file, output)
        }
        [command, file] if command == "fmt" => {
            let (_, analysis) = analyze_file(file)?;
            let formatted = super::format::format(&analysis.parsed);
            // Validate before printing, including limits on the expanded layout.
            let checked = analyze(&formatted)
                .map_err(|e| format!("{file}: invalid formatted output: {}", e.message))?;
            if super::format::format(&checked.parsed) != formatted {
                return Err(format!("{file}: formatting would not be idempotent"));
            }
            print!("{formatted}");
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
