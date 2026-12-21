use super::aot_native;
use super::edit;
use super::error::{Diagnostic, Error, Result};
use super::hir::{self, HirProgram};
use super::jit;
use super::json;
use super::linker;
use super::mir::{self, MirProgram};
use super::modules::{self, Project};
use super::syntax::{self, Parsed};
use super::verify;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

pub mod project;

pub const USAGE: &str = "usage: sangc v2 run [--json] FILE [-- PROGRAM_ARGS...] | verify FILE [--json] [--opt-check] [--cert DIR] | check [--json] [--lib] FILE [--canonical] | build [--json] [--native] [-g|--debug] [--target linux-x86_64|windows-x86_64] FILE -o OUTPUT [--canonical] | fmt FILE | inspect FILE [--fn NAME] [--json|--brief] | patch [--json|--brief] [--test] [--write] FILE ID REV REPLACEMENT | patch [--json|--brief] [--test] [--write] FILE --batch JSON_OR_PATH";

type CliResult<T> = std::result::Result<T, Diagnostic>;

struct Certificate {
    function: String,
    file: String,
    reason: Option<String>,
}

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

/// Library-style analysis: functions are checkable without an entry point.
pub fn analyze_lib(source: &str) -> Result<Analysis> {
    if source.len() > 1024 * 1024 {
        return Err(Error::new("input exceeds 1 MiB limit"));
    }
    let parsed = syntax::parse(source)?;
    let hir = hir::lower_modules(&[&parsed.program], false)?;
    let mir = mir::build(&hir)?;
    Ok(Analysis { parsed, hir, mir })
}

fn analyze_file(file: &str) -> CliResult<Project> {
    analyze_with_debug(file, false)
}

fn analyze_module(file: &str) -> CliResult<Project> {
    let source = fs::read_to_string(file)
        .map_err(|e| Diagnostic::new(file, "", Error::new(e.to_string())))?;
    modules::load_module(file, source)
}

fn analyze_with_debug(file: &str, debug: bool) -> CliResult<Project> {
    let source = fs::read_to_string(file)
        .map_err(|e| Diagnostic::new(file, "", Error::new(e.to_string())))?;
    modules::load_for_build(file, source, debug)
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

fn build(
    file: &str,
    output: &str,
    flags: &Flags,
    explicit_target: Option<aot_native::BuildTarget>,
) -> CliResult<()> {
    let analysis = analyze_with_debug(file, flags.debug)?;
    if flags.canonical {
        require_canonical(file, &analysis)?;
    }
    let requested_output = PathBuf::from(output);
    if requested_output.as_os_str().is_empty() {
        return Err("output path is empty".into());
    }
    let target =
        explicit_target.unwrap_or_else(|| aot_native::BuildTarget::infer(&requested_output));
    if flags.debug && target == aot_native::BuildTarget::WindowsX86_64 {
        return Err("DWARF debug info is not supported for windows-x86_64".into());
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
    let staged_output = temp.0.join("output");
    let object = aot_native::compile_with_sources(
        &analysis.mir,
        &analysis.debug_sources,
        target,
        flags.native,
    )
    .map_err(|e| Diagnostic::new(file, &analysis.source, e))?;
    let print_result = !analysis.hir.writes_bytes;
    let runtime = aot_native::runtime_object(target, print_result);
    let mut runtimes: Vec<&[u8]> = vec![runtime];
    runtimes.extend(aot_native::inflate_kernel_objects(target));
    let executable = linker::link(&object, &runtimes, target.object_format())
        .map_err(|e| Diagnostic::new(file, &analysis.source, e))?;
    fs::write(&staged_output, executable)
        .map_err(|e| format!("{}: {e}", staged_output.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&staged_output, fs::Permissions::from_mode(0o755))
            .map_err(|e| format!("{}: {e}", staged_output.display()))?;
    }
    fs::rename(&staged_output, &output).map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(())
}

fn stream_field(name: &str, bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => format!(r#""{name}":"{}""#, json::escape(text)),
        Err(_) => format!(r#""{name}_bytes":{bytes:?}"#),
    }
}

fn run_file(file: &str, args: &[String], json: bool) -> CliResult<i32> {
    let analysis = analyze_file(file)?;
    if json {
        // Runtime traps exit the process, and externs may write arbitrary
        // bytes. Keep those streams separate from the diagnostic document.
        let output = Command::new(std::env::current_exe().map_err(|e| e.to_string())?)
            .args(["v2", "run", file, "--"])
            .args(args)
            .stdin(Stdio::inherit())
            .output()
            .map_err(|e| e.to_string())?;
        let ok = output.status.success();
        let diagnostics = if ok {
            String::new()
        } else {
            let message = String::from_utf8_lossy(&output.stderr);
            let error = if message.is_empty() {
                format!("program exited with {}", output.status)
            } else {
                message.trim_end().to_owned()
            };
            format!("{{{}}}", Diagnostic::from(error).json_fields(file))
        };
        let code = output
            .status
            .code()
            .map_or_else(|| "null".into(), |code| code.to_string());
        let stdout = stream_field("stdout", &output.stdout);
        let stderr = stream_field("stderr", &output.stderr);
        println!(
            r#"{{"ok":{ok},"diagnostics":[{diagnostics}],"exit_code":{code},{stdout},{stderr}}}"#
        );
        return Ok(i32::from(!ok));
    }
    let value = jit::execute_named(&analysis.mir, file, args)
        .map_err(|e| Diagnostic::new(file, &analysis.source, e))?;
    if analysis.hir.writes_bytes {
        std::io::stdout()
            .flush()
            .map_err(|_| "sang runtime error: stdout write failed")?;
    } else {
        println!("{value}");
    }
    Ok(0)
}

/// Reject a source file that `sangc v2 fmt` would rewrite, with the position
/// of the first differing byte.
fn require_canonical(file: &str, project: &Project) -> CliResult<()> {
    let formatted = super::format::format(&project.parsed);
    if formatted == project.source {
        return Ok(());
    }
    let position = project
        .source
        .bytes()
        .zip(formatted.bytes())
        .position(|(left, right)| left != right)
        .unwrap_or(project.source.len().min(formatted.len()));
    let message = format!(
        "source is not canonical; first difference at byte {position}; \
         run `sangc v2 fmt {file}` to rewrite it"
    );
    Err(Diagnostic::new(
        file,
        &project.source,
        Error::at(message, position..position),
    ))
}

fn write_patch(
    file: &str,
    revision: &str,
    source: &str,
    checks: Option<&project::PatchChecks>,
) -> CliResult<()> {
    replace_source(file, source, || {
        if let Some(checks) = checks {
            if !checks.still_current(file)? {
                return Err("stale revision: application or tests changed during patch".into());
            }
        }
        Ok(analyze_module(file)?.revision == revision)
    })
}

fn replace_source(
    file: &str,
    source: &str,
    still_current: impl FnOnce() -> CliResult<bool>,
) -> CliResult<()> {
    let path = fs::canonicalize(file).map_err(|e| e.to_string())?;
    let parent = path.parent().ok_or("expected a source file")?;
    let temp = Temp(unique_staging_dir(parent)?);
    let staged = temp.0.join("source");
    fs::write(&staged, source).map_err(|e| e.to_string())?;
    // Serialize cooperating writers across the final revision check and
    // rename. A waiter can have the old inode open, so always re-read by path.
    #[cfg(unix)]
    let _lock = {
        let entry = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| e.to_string())?;
        entry.lock().map_err(|e| e.to_string())?;
        entry
    };
    let permissions = fs::metadata(&path)
        .map_err(|e| e.to_string())?
        .permissions();
    fs::set_permissions(&staged, permissions).map_err(|e| e.to_string())?;
    // Compilation can take time. Check the entire import graph again as
    // close as possible to the same-filesystem rename.
    if !still_current()? || fs::canonicalize(file).ok().as_ref() != Some(&path) {
        return Err("stale revision: source or imports changed during patch".into());
    }
    fs::rename(staged, path).map_err(|e| e.to_string())?;
    Ok(())
}

#[derive(Default)]
struct Flags {
    opt_check: bool,
    cert: Option<String>,
    canonical: bool,
    json: bool,
    brief: bool,
    test: bool,
    write: bool,
    debug: bool,
    native: bool,
}

fn patch(file: &str, requests: &[edit::BatchEdit], flags: &Flags) -> CliResult<i32> {
    let json = flags.json;
    let write = flags.write;
    let analysis = analyze_module(file)?;
    let prepared = match edit::prepare_edits(
        &analysis.source,
        &analysis.revision,
        requests,
        &analysis.hir,
        &analysis.parsed.cst,
    ) {
        Ok(prepared) => prepared,
        Err(diagnostics) if json => {
            let report = edit::BatchReport {
                ok: false,
                revision: analysis.revision,
                diagnostics,
                applied: None,
            };
            print!("{}", report.to_json_with_source(file, &analysis.source));
            return Ok(1);
        }
        Err(diagnostics) => {
            return Err(Diagnostic::new(
                file,
                &analysis.source,
                diagnostics.into_iter().next().unwrap().into_error(),
            ));
        }
    };
    let diagnose = |e| Diagnostic::new(file, &prepared.source, e);
    prepared.verify_structure().map_err(diagnose)?;
    let updated = modules::load_module(file, prepared.source.clone())?;
    jit::compile_check(&updated.mir).map_err(diagnose)?;
    prepared
        .verify(&analysis.hir, &updated.hir)
        .map_err(diagnose)?;
    let checks = flags
        .test
        .then(|| project::PatchChecks::run(file, &prepared.source))
        .transpose()?;
    if write {
        write_patch(file, &analysis.revision, &prepared.source, checks.as_ref())?;
    }
    if json {
        print!(
            "{}",
            prepared
                .report(analysis.revision, updated.revision)
                .to_patch_json(file, flags.brief, write, checks.map(|checks| checks.passed))
        );
    } else {
        print!("{}", prepared.source);
    }
    Ok(0)
}

fn dispatch(
    args: &[String],
    flags: &Flags,
    target: Option<aot_native::BuildTarget>,
) -> CliResult<i32> {
    let Flags {
        canonical, json, ..
    } = *flags;
    match args {
        [command, file] if command == "verify" && !canonical => {
            let project = analyze_module(file)?;
            let checks = verify::check(&project.hir, flags.opt_check.then_some(&project.mir))
                .map_err(|e| Diagnostic::new(file, &project.source, e))?;
            let mut certificates = Vec::new();
            if let Some(dir) = &flags.cert {
                let exports = verify::export::export(&project.hir, Path::new(dir))
                    .map_err(|e| Diagnostic::new(file, &project.source, Error::new(e)))?;
                for e in exports {
                    match e.result {
                        Ok(name) => certificates.push(Certificate {
                            function: e.function,
                            file: format!("{}/{}", dir.trim_end_matches('/'), name),
                            reason: None,
                        }),
                        Err(reason) => certificates.push(Certificate {
                            function: e.function,
                            file: String::new(),
                            reason: Some(reason),
                        }),
                    }
                }
            }
            let mut report = verify::format_report(&checks, json);
            if json && !certificates.is_empty() {
                let entries: Vec<String> = certificates
                    .iter()
                    .map(|c| match &c.reason {
                        None => format!(
                            r#"{{"function":"{}","status":"certified","file":"{}"}}"#,
                            json::escape(&c.function),
                            json::escape(&c.file)
                        ),
                        Some(reason) => format!(
                            r#"{{"function":"{}","status":"unsupported","reason":"{}"}}"#,
                            json::escape(&c.function),
                            json::escape(reason)
                        ),
                    })
                    .collect();
                let certs = format!(r#","certificates":[{}]"#, entries.join(","));
                if let Some(end) = report.rfind('}') {
                    report.replace_range(end..end + 1, &certs);
                    report.push('}');
                }
            }
            println!("{report}");
            if !json {
                for c in &certificates {
                    match &c.reason {
                        None => println!("cert {} {}", c.function, c.file),
                        Some(reason) => println!("cert-unsupported {} {reason}", c.function),
                    }
                }
            }
            return Ok(i32::from(!verify::verified(&checks)));
        }
        [command, file] if command == "run" => return run_file(file, &[], json),
        [command, file, sep, program_args @ ..] if command == "run" && sep == "--" => {
            return run_file(file, program_args, json);
        }
        [command, file] | [command, _, file]
            if command == "check" && (args.len() == 2 || args[1] == "--lib") =>
        {
            let analysis = if args.len() == 3 {
                analyze_module(file)?
            } else {
                analyze_file(file)?
            };
            if canonical {
                require_canonical(file, &analysis)?;
            }
            jit::compile_check(&analysis.mir)
                .map_err(|e| Diagnostic::new(file, &analysis.source, e))?;
        }
        [command, file, flag, output] if command == "build" && flag == "-o" => {
            build(file, output, flags, target)?;
        }
        [command, file] if command == "fmt" && !json => {
            let analysis = analyze_module(file)?;
            let formatted = super::format::format(&analysis.parsed);
            let checked = modules::load_module(file, formatted)
                .map_err(|e| format!("invalid formatted output: {e}"))?;
            if super::format::format(&checked.parsed) != checked.source {
                return Err(format!("{file}: formatting would not be idempotent").into());
            }
            print!("{}", checked.source);
        }
        [command, file] | [command, file, _, _]
            if command == "inspect" && !canonical && (args.len() == 2 || args[2] == "--fn") =>
        {
            let analysis = analyze_module(file)?;
            let format = if flags.brief {
                edit::InspectFormat::Brief
            } else if json {
                edit::InspectFormat::Json
            } else {
                edit::InspectFormat::Text
            };
            let output = edit::inspect_with_revision(
                &analysis.hir,
                &analysis.source,
                &analysis.parsed.cst,
                &analysis.revision,
                args.get(3).map(String::as_str),
                format,
            )
            .map_err(|e| Diagnostic::new(file, &analysis.source, e))?;
            print!("{output}");
            return Ok(0);
        }
        [command, file, id, rev, expr] if command == "patch" => {
            return patch(
                file,
                &[edit::BatchEdit {
                    id: id.clone(),
                    rev: rev.clone(),
                    expr: expr.clone(),
                }],
                flags,
            );
        }
        [command, file, flag, batch] | [command, flag, batch, file]
            if command == "patch" && flag == "--batch" =>
        {
            let text = fs::read_to_string(batch).unwrap_or_else(|_| batch.to_owned());
            return patch(file, &edit::parse_batch(&text)?, flags);
        }
        _ => return Err(USAGE.into()),
    }
    if json {
        println!(r#"{{"ok":true,"diagnostics":[]}}"#);
    }
    Ok(0)
}

pub fn run(args: &[String]) -> std::result::Result<i32, String> {
    let mut flags = Flags::default();
    let mut target: CliResult<Option<aot_native::BuildTarget>> = Ok(None);
    let mut rest = Vec::new();
    let mut compiler_args = true;
    let patch = args.first().is_some_and(|cmd| cmd == "patch");
    let inspect = args.first().is_some_and(|cmd| cmd == "inspect");
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-o" if compiler_args && rest.first().is_some_and(|cmd| cmd == "build") => {
                rest.push(arg.clone());
                rest.extend(args.next().cloned());
            }
            "-g" | "--debug" if compiler_args && rest.first().is_some_and(|cmd| cmd == "build") => {
                flags.debug = true
            }
            "--native" if compiler_args && rest.first().is_some_and(|cmd| cmd == "build") => {
                flags.native = true
            }
            _ if compiler_args
                && rest.first().is_some_and(|cmd| cmd == "build")
                && (arg == "--target" || arg.starts_with("--target=")) =>
            {
                let value = arg.strip_prefix("--target=").or_else(|| {
                    args.next_if(|next| !next.starts_with('-'))
                        .map(String::as_str)
                });
                // Finish parsing so a later --json also formats target errors.
                target = target.and_then(|_| {
                    let value = value
                        .filter(|v| !v.is_empty())
                        .ok_or("missing value for --target")?;
                    aot_native::BuildTarget::parse(value)
                        .map(Some)
                        .ok_or_else(|| format!("unsupported target {value}").into())
                });
            }
            "--json" if compiler_args => flags.json = true,
            "--opt-check" if compiler_args && rest.first().is_some_and(|cmd| cmd == "verify") => {
                flags.opt_check = true;
            }
            "--cert" if compiler_args && rest.first().is_some_and(|cmd| cmd == "verify") => {
                flags.cert = args.next_if(|next| !next.starts_with('-')).cloned();
            }
            "--brief" if compiler_args && (patch || inspect) => {
                flags.brief = true;
                flags.json = true;
            }
            "--test" if compiler_args && patch => flags.test = true,
            "--write" if compiler_args && patch => flags.write = true,
            "--canonical" if compiler_args => flags.canonical = true,
            _ => {
                if arg == "--" {
                    compiler_args = false;
                }
                rest.push(arg.clone());
            }
        }
    }
    flags.json |= patch && rest.iter().any(|arg| arg == "--batch");
    let file = match rest.as_slice() {
        [_, flag, _, file] if flag == "--batch" => file.as_str(),
        [_, file, ..] => file.as_str(),
        _ => "",
    };
    match target.and_then(|target| dispatch(&rest, &flags, target)) {
        Err(e) if flags.json => {
            println!(
                r#"{{"ok":false,"diagnostics":[{{{}}}]}}"#,
                e.json_fields(file)
            );
            Ok(1)
        }
        result => result.map_err(|e| e.to_string()),
    }
}
