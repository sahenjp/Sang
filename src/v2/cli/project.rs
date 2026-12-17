//! Conventional v2 projects. Explicit legacy file commands stay on their old path.
use crate::v2::{error, format, jit, modules, syntax};
use std::{fs, path::Path};

mod test;

pub const HELP: &str = "Sang projects (run in the project directory)
  sangc new DIR                         Create an application and sample tests
  sangc run [--json] [-- ARGS...]       Run src/main.sg
  sangc check [--all] [--json]          Check the application, including test modules with --all
  sangc build [--json] [--native] [-g] [-o PATH]   Build a standalone executable (target/app)
  sangc fmt [--check | --write]         Check or format src/ and tests/
  sangc test [FILE] [--list] [--filter TEXT] [--json]   Run test_* functions in tests/*.sg";

const MAIN: &str = "src/main.sg";

/// Keep the candidate private until the application and every test pass.
/// Recheck the selected test files and their import graphs under the patch
/// writer's lock, so a change to a caller cannot silently bypass validation.
pub(super) struct PatchChecks {
    _dir: super::Temp,
    overlay: modules::Overlay,
    revisions: Vec<(String, String)>,
    pub(super) passed: usize,
}

fn project_revisions(
    overlay: &modules::Overlay,
    compile: bool,
) -> super::CliResult<Vec<(String, String)>> {
    let mut included = false;
    let mut revisions = Vec::new();
    let tests = source_files("tests", false)?;
    for file in std::iter::once(MAIN.to_owned()).chain(tests) {
        let text = modules::read_entry(&file, Some(overlay)).map_err(|e| format!("{file}: {e}"))?;
        let project = modules::load_candidate(&file, text, overlay, file == MAIN)?;
        if compile {
            validate_root(&file, &project)?;
        }
        included |= project.inputs.iter().any(|path| {
            path == &overlay.target || fs::canonicalize(path).ok().as_ref() == Some(&overlay.target)
        });
        revisions.push((file, project.revision));
    }
    if !included {
        return Err("patch target is not used by src/main.sg or tests/*.sg".into());
    }
    Ok(revisions)
}

impl PatchChecks {
    pub(super) fn run(file: &str, candidate: &str) -> super::CliResult<Self> {
        let target = fs::canonicalize(file).map_err(|e| format!("{file}: {e}"))?;
        let dir = super::Temp(super::unique_staging_dir(&std::env::temp_dir())?);
        let staged = dir.0.join("candidate.sg");
        fs::write(&staged, candidate).map_err(|e| format!("cannot stage test input: {e}"))?;
        let overlay = modules::Overlay { target, staged };
        let revisions = project_revisions(&overlay, true)?;
        let passed = test::verify(&overlay)?;
        Ok(Self {
            _dir: dir,
            overlay,
            revisions,
            passed,
        })
    }

    pub(super) fn still_current(&self, file: &str) -> super::CliResult<bool> {
        Ok(
            fs::canonicalize(file).ok().as_ref() == Some(&self.overlay.target)
                && project_revisions(&self.overlay, false)? == self.revisions,
        )
    }
}

pub fn dispatch(args: &[String]) -> Option<Result<i32, String>> {
    let (cmd, rest) = args.split_first()?;
    let flags = rest.iter().map(String::as_str).collect::<Vec<_>>();
    let flags = flags.as_slice();
    Some(match cmd.as_str() {
        "new" => match flags {
            [dir] if !dir.starts_with('-') => create(Path::new(dir)),
            _ => Err("usage: sangc new DIR".into()),
        },
        "test" => test::run(flags),
        "fmt" => match flags {
            [] | ["--check"] => format_project(false),
            ["--write"] => format_project(true),
            _ => Err("usage: sangc fmt [--check | --write]".into()),
        },
        "check" if matches!(flags, ["--all"] | ["--all", "--json"] | ["--json", "--all"]) => {
            check_all(flags.contains(&"--json"))
        }
        "check" if matches!(flags, [] | ["--json"]) => {
            let mut args = vec![cmd.clone(), MAIN.into()];
            args.extend_from_slice(rest);
            super::run(&args)
        }
        "run" if matches!(flags, [] | ["--json"] | ["--", ..] | ["--json", "--", ..]) => {
            let mut args = vec![cmd.clone(), MAIN.into()];
            args.extend_from_slice(rest);
            super::run(&args)
        }
        "build" if flags.first().is_none_or(|arg| arg.starts_with('-')) => build(rest),
        _ => return None,
    })
}

// Check every root separately, so independent test files may reuse names.
// Compiling a test module must never run a test or its effects.
fn check_root(file: &str) -> super::CliResult<()> {
    let project = if file == MAIN {
        super::analyze_file(file)?
    } else {
        super::analyze_module(file)?
    };
    validate_root(file, &project)
}

fn validate_root(file: &str, project: &modules::Project) -> super::CliResult<()> {
    if file != MAIN {
        test::test_names(&project.parsed.program)
            .map_err(|e| error::Diagnostic::new(file, &project.source, e))?;
        if project.hir.functions.iter().any(|f| f.name == "main") {
            return Err(error::Diagnostic::new(
                file,
                &project.source,
                error::Error::new("test modules must not import main"),
            ));
        }
    }
    jit::compile_check(&project.mir).map_err(|e| error::Diagnostic::new(file, &project.source, e))
}

fn check_all(json: bool) -> Result<i32, String> {
    let mut roots = vec![MAIN.to_owned()];
    match Path::new("tests").try_exists() {
        Ok(true) => match source_files("tests", false) {
            Ok(files) => roots.extend(files),
            Err(e) => return project_error(e, json),
        },
        Ok(false) => {}
        Err(e) => return project_error(format!("tests: {e}"), json),
    }
    let mut errors = Vec::new();
    for file in &roots {
        if let Err(e) = check_root(file) {
            errors.push(if json {
                format!("{{{}}}", e.json_fields(file))
            } else {
                e.to_string()
            });
        }
    }
    let ok = errors.is_empty();
    if json {
        println!(
            r#"{{"ok":{ok},"checked":{},"diagnostics":[{}]}}"#,
            roots.len(),
            errors.join(",")
        );
    } else if !ok {
        return Err(errors.join("\n"));
    }
    Ok(i32::from(!ok))
}

fn build(rest: &[String]) -> Result<i32, String> {
    let mut args = vec!["build".into(), MAIN.into()];
    let mut json = false;
    let mut has_output = false;
    let mut flags = rest.iter();
    while let Some(flag) = flags.next() {
        match flag.as_str() {
            "--json" => json = true,
            "-o" => {
                has_output = true;
                flags.next(); // A literal output path may look like a flag.
            }
            "-g" | "--debug" | "--native" => {}
            _ => {
                return project_error(
                    "usage: sangc build [--json] [--native] [-g] [-o PATH]".into(),
                    json || flags.any(|arg| arg == "--json"),
                )
            }
        }
    }
    args.extend_from_slice(rest);
    if !has_output {
        args.extend(["-o".into(), "target/app".into()]);
        // Let the compiler diagnose a missing entry using the requested format.
        if Path::new(MAIN).is_file() {
            if let Err(error) = fs::create_dir_all("target") {
                return project_error(format!("target: {error}"), json);
            }
        }
    }
    super::run(&args)
}

fn project_error(message: String, json: bool) -> Result<i32, String> {
    if !json {
        return Err(message);
    }
    let fields = error::Diagnostic::from(message).json_fields(MAIN);
    println!(r#"{{"ok":false,"diagnostics":[{{{fields}}}]}}"#);
    Ok(1)
}

fn create(root: &Path) -> Result<i32, String> {
    fs::create_dir(root).map_err(|e| format!("cannot create {}: {e}", root.display()))?;
    for dir in ["src", "tests"] {
        let path = root.join(dir);
        fs::create_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    for (name, source) in [
        (MAIN, include_str!("../../../examples/v2/hello/src/main.sg")),
        (
            "src/greeting.sg",
            include_str!("../../../examples/v2/hello/src/greeting.sg"),
        ),
        (
            "tests/greeting.sg",
            include_str!("../../../examples/v2/hello/tests/greeting.sg"),
        ),
        (".gitignore", "/target/\n"),
    ] {
        let path = root.join(name);
        fs::write(&path, source).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!(
        "Created {}. Run sangc test and sangc run inside it.",
        root.display()
    );
    Ok(0)
}

fn source_files(root: &str, recursive: bool) -> Result<Vec<String>, String> {
    let mut pending = vec![Path::new(root).to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = pending.pop() {
        let entries = fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            let ty = entry.file_type().map_err(|e| e.to_string())?;
            let path = entry.path();
            if recursive && ty.is_dir() {
                pending.push(path);
            } else if ty.is_file() && path.extension().is_some_and(|ext| ext == "sg") {
                files.push(
                    path.to_str()
                        .ok_or("source paths must be UTF-8")?
                        .to_owned(),
                );
            }
        }
    }
    files.sort();
    Ok(files)
}

fn format_project(write: bool) -> Result<i32, String> {
    let mut files = source_files("src", true)?;
    if Path::new("tests").exists() {
        files.extend(source_files("tests", true)?);
    }
    if files.is_empty() {
        return Err("no Sang sources in src/ or tests/".into());
    }
    // Parse every file before writing any. Library and test modules need no main.
    let mut changes = Vec::new();
    for file in files {
        let source = fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?;
        let parse = |s: &str| syntax::parse(s).map_err(|e| error::render(&e, s, &file));
        let formatted = format::format(&parse(&source)?);
        if source != formatted {
            if format::format(&parse(&formatted)?) != formatted {
                return Err(format!("{file}: formatting would not be idempotent"));
            }
            changes.push((file, source, formatted));
        }
    }
    for (file, original, formatted) in &changes {
        if write {
            super::replace_source(file, formatted, || {
                Ok(fs::read_to_string(file).map_err(|e| e.to_string())? == *original)
            })
            .map_err(|e| e.to_string())?;
        }
        println!("{file}");
    }
    if !changes.is_empty() && !write {
        return Err("formatting required; run sangc fmt --write".into());
    }
    Ok(0)
}
