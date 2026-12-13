use super::aot_native;
use super::edit;
use super::error::{render, Error, Result};
use super::hir::{self, HirProgram};
use super::jit;
use super::mir::{self, MirProgram};
use super::modules::{self, Project};
use super::syntax::{self, Parsed};
use std::fs;
use std::io::Write;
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

fn analyze_file(file: &str) -> std::result::Result<Project, String> {
    let source = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    modules::load(file, source)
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

#[cfg(unix)]
fn same_file_identity(left: &Path, right: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;

    match (fs::metadata(left), fs::metadata(right)) {
        (Ok(left), Ok(right)) => left.dev() == right.dev() && left.ino() == right.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_file_identity(_left: &Path, _right: &Path) -> bool {
    false
}

fn output_overwrites_source(source: &Path, output: &Path) -> bool {
    if same_file_identity(source, output) {
        return true;
    }
    let Ok(source) = fs::canonicalize(source) else {
        return false;
    };
    canonical_output(output).is_some_and(|output| output == source)
}

fn absolute_path(path: &Path) -> std::result::Result<PathBuf, String> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .map_err(|e| format!("current directory: {e}"))
}

fn resolved_output(path: &Path) -> std::result::Result<PathBuf, String> {
    let absolute = absolute_path(path)?;
    let name = absolute
        .file_name()
        .ok_or_else(|| "output path must name a file".to_owned())?;
    let parent = absolute
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .ok_or_else(|| "output path must have a parent directory".to_owned())?;
    let parent = fs::canonicalize(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    Ok(parent.join(name))
}

#[cfg(unix)]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;

    fs::DirBuilder::new().mode(0o700).create(path)
}

#[cfg(not(unix))]
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    fs::create_dir(path)
}

fn unique_staging_dir(parent: &Path) -> std::result::Result<PathBuf, String> {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|time| time.as_nanos())
        .unwrap_or(0);
    for attempt in 0..100u32 {
        let dir = parent.join(format!(
            ".sangc-v2-build-{}-{unique}-{attempt}",
            process::id()
        ));
        match create_private_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("{}: {error}", dir.display())),
        }
    }
    Err("could not create a unique build directory".into())
}

fn build(file: &str, output: &str) -> std::result::Result<i32, String> {
    let analysis = analyze_file(file)?;
    jit::check_imports(&analysis.mir.externs).map_err(|e| format!("{file}: {}", e.message))?;
    let requested_output = PathBuf::from(output);
    if requested_output.as_os_str().is_empty() {
        return Err("output path is empty".into());
    }
    let output = resolved_output(&requested_output)?;
    if analysis
        .inputs
        .iter()
        .any(|source| output_overwrites_source(source, &output))
    {
        return Err("output would overwrite source".into());
    }
    let parent = output
        .parent()
        .ok_or_else(|| "output path must have a parent directory".to_owned())?;
    let temp = Temp(unique_staging_dir(parent)?);
    let object_file = temp.0.join("program.o");
    let runtime_file = temp.0.join("runtime.c");
    let staged_output = temp.0.join("output");
    let object =
        aot_native::compile_object(&analysis.mir).map_err(|e| format!("{file}: {}", e.message))?;
    fs::write(&object_file, object).map_err(|e| format!("{}: {e}", object_file.display()))?;
    fs::write(&runtime_file, aot_native::RUNTIME_SOURCE)
        .map_err(|e| format!("{}: {e}", runtime_file.display()))?;
    let print_result = format!(
        "-D{}={}",
        aot_native::PRINT_RESULT_DEFINE,
        u8::from(!analysis.hir.writes_bytes)
    );
    let linker = || std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    // A static link skips the dynamic loader's relocation work at startup,
    // which every AOT binary pays on every run. Hosts without a static libc
    // fall back to the default dynamic link, so a missing libc.a is not an
    // error; a genuine failure is reported by the second attempt.
    let link = |extra: &[&str]| {
        Command::new(linker())
            .args(["-std=c11", "-O2"])
            .args(extra)
            .arg(&print_result)
            .arg(&runtime_file)
            .arg(&object_file)
            .arg("-o")
            .arg(&staged_output)
            .status()
    };
    let status = match link(&["-static"]) {
        Ok(status) if status.success() => status,
        _ => link(&[]).map_err(|e| format!("native linker: {e}"))?,
    };
    if !status.success() {
        return Err("native link failed".into());
    }
    fs::rename(&staged_output, &output).map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(0)
}

fn run_file(file: &str, args: &[String]) -> std::result::Result<i32, String> {
    let analysis = analyze_file(file)?;
    let value = jit::execute_with_args(&analysis.mir, args)
        .map_err(|e| format!("{file}: {}", e.message))?;
    if analysis.hir.writes_bytes {
        std::io::stdout()
            .flush()
            .map_err(|_| "sang runtime error: stdout write failed")?;
    } else {
        println!("{value}");
    }
    Ok(0)
}

pub fn run(args: &[String]) -> std::result::Result<i32, String> {
    match args {
        [command, file] if command == "run" => run_file(file, &[]),
        [command, file, separator, program_args @ ..] if command == "run" && separator == "--" => {
            run_file(file, program_args)
        }
        [command, file] if command == "check" => {
            let analysis = analyze_file(file)?;
            jit::compile_check(&analysis.mir).map_err(|e| format!("{file}: {}", e.message))?;
            Ok(0)
        }
        [command, file, output_flag, output] if command == "build" && output_flag == "-o" => {
            build(file, output)
        }
        [command, file] if command == "fmt" => {
            let analysis = analyze_file(file)?;
            let formatted = super::format::format(&analysis.parsed);
            // Validate before printing, including limits on the expanded layout.
            let checked = modules::load(file, formatted)
                .map_err(|e| format!("invalid formatted output: {e}"))?;
            if super::format::format(&checked.parsed) != checked.source {
                return Err(format!("{file}: formatting would not be idempotent"));
            }
            print!("{}", checked.source);
            Ok(0)
        }
        [command, file] if command == "inspect" => {
            let analysis = analyze_file(file)?;
            print!(
                "{}",
                edit::inspect(&analysis.hir, &analysis.source, &analysis.parsed.cst)
            );
            Ok(0)
        }
        [command, file, id, expected_revision, replacement] if command == "patch" => {
            let analysis = analyze_file(file)?;
            let (candidate, expected) = edit::prepare_patch(
                &analysis.source,
                id,
                expected_revision,
                replacement,
                &analysis.hir,
            )
            .map_err(|e| render(&e, &analysis.source, file))?;
            let updated = modules::load(file, candidate)?;
            jit::compile_check(&updated.mir).map_err(|e| format!("{file}: {}", e.message))?;
            edit::verify_patch(id, &analysis.hir, &updated.hir, expected)
                .map_err(|e| render(&e, &updated.source, file))?;
            print!("{}", updated.source);
            Ok(0)
        }
        _ => Err(USAGE.into()),
    }
}
