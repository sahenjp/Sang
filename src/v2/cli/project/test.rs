//! Each test gets a fresh JIT process. Runtime traps terminate that process
//! without losing the remaining tests or corrupting the JSON report.
use crate::v2::{error, jit, json::escape, modules, syntax};
use std::{
    io::{self, Read},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const USAGE: &str = "usage: sangc test [FILE] [--list] [--filter TEXT] [--json]";
const LIMIT: Duration = Duration::from_secs(10);

fn discover(
    file: &str,
    overlay: Option<&modules::Overlay>,
) -> Result<(String, Vec<String>), String> {
    let source = modules::read_entry(file, overlay).map_err(|e| format!("{file}: {e}"))?;
    let parsed = syntax::parse(&source).map_err(|e| error::render(&e, &source, file))?;
    let names = test_names(&parsed.program).map_err(|e| error::render(&e, &source, file))?;
    Ok((source, names))
}

pub(super) fn test_names(program: &syntax::Program) -> error::Result<Vec<String>> {
    let mut names = Vec::new();
    for f in &program.functions {
        if f.name == "main" {
            return Err(error::Error::at(
                "test files must not define main",
                f.name_span.clone(),
            ));
        }
        if f.name.starts_with("test_") {
            if f.body.is_none()
                || !f.params.is_empty()
                || !f.generics.is_empty()
                || !f.effects.is_empty()
                || f.return_type != syntax::ParamType::Named("bool".into())
            {
                return Err(error::Error::at(
                    format!("expected fn {}() bool", f.name),
                    f.name_span.clone(),
                ));
            }
            names.push(f.name.clone());
        }
    }
    Ok(names)
}

fn child(file: &str, name: &str, overlay: Option<&modules::Overlay>) -> Result<i32, String> {
    let (mut source, names) = discover(file, overlay)?;
    if !names.iter().any(|n| n == name) {
        return Err(format!("{file}: unknown test {name}"));
    }
    source.push_str(&format!(
        "\nfn main() i64 {{ if {name}() {{ 1 }} else {{ 0 }} }}\n"
    ));
    let project = match overlay {
        Some(change) => modules::load_candidate(file, source, change, true),
        None => modules::load(file, source),
    }
    .map_err(|e| e.to_string())?;
    match jit::execute_named(&project.mir, file, &[]).map_err(|e| e.to_string())? {
        1 => Ok(0),
        _ => Err("returned false".into()),
    }
}

fn execute(
    file: &str,
    name: &str,
    overlay: Option<&modules::Overlay>,
) -> io::Result<Option<String>> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["test", "--run-case", file, name]);
    if let Some(overlay) = overlay {
        cmd.arg("--overlay")
            .arg(&overlay.target)
            .arg(&overlay.staged);
    }
    let mut process = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stderr = process.stderr.take().unwrap();
    let reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stderr.by_ref().take(8192).read_to_end(&mut bytes);
        let _ = io::copy(&mut stderr, &mut io::sink());
        String::from_utf8_lossy(&bytes).trim_end().to_owned()
    });
    let start = Instant::now();
    let status = loop {
        if let Some(status) = process.try_wait()? {
            break Some(status);
        }
        if start.elapsed() >= LIMIT {
            let _ = process.kill();
            process.wait()?;
            break None;
        }
        thread::sleep(Duration::from_millis(2));
    };
    let message = reader
        .join()
        .map_err(|_| io::Error::other("failed to collect test output"))?;
    Ok(match status {
        None => Some(format!("timed out after {} seconds", LIMIT.as_secs())),
        Some(status) if status.success() => None,
        Some(status) if message.is_empty() => Some(status.to_string()),
        Some(_) => Some(message),
    })
}

struct Case {
    file: String,
    name: String,
    error: Option<String>,
}

fn suite(mut args: &[&str], overlay: Option<&modules::Overlay>) -> Result<Vec<Case>, String> {
    let mut file = None;
    let mut filter = None;
    let mut list = false;
    while let Some((&arg, rest)) = args.split_first() {
        args = rest;
        match arg {
            "--json" => {}
            "--list" if !list => list = true,
            "--filter" if filter.is_none() => {
                let (&pattern, rest) = args.split_first().ok_or(USAGE)?;
                if pattern.is_empty() || pattern.starts_with('-') {
                    return Err(USAGE.into());
                }
                filter = Some(pattern);
                args = rest;
            }
            _ if !arg.starts_with('-') && file.is_none() => file = Some(arg),
            _ => return Err(USAGE.into()),
        }
    }
    let files = match file {
        Some(file) => vec![file.to_owned()],
        None => super::source_files("tests", false)?,
    };
    let mut cases = Vec::new();
    for file in files {
        let names = match discover(&file, overlay) {
            Ok((_, names)) => names,
            Err(message) => {
                cases.push(Case {
                    file,
                    name: "<discovery>".into(),
                    error: Some(message),
                });
                continue;
            }
        };
        for name in names {
            if filter.is_some_and(|pattern| !name.contains(pattern)) {
                continue;
            }
            let error = if list {
                None
            } else {
                execute(&file, &name, overlay).map_err(|e| format!("{file}: {e}"))?
            };
            cases.push(Case {
                file: file.clone(),
                name,
                error,
            });
        }
    }
    if cases.is_empty() {
        return Err("no matching tests; expected fn test_name() bool".into());
    }
    Ok(cases)
}

pub(super) fn verify(overlay: &modules::Overlay) -> Result<usize, String> {
    let cases = suite(&[], Some(overlay))?;
    let failures = cases
        .iter()
        .filter_map(|case| {
            let error = case.error.as_ref()?;
            Some(format!("{}::{}: {error}", case.file, case.name))
        })
        .collect::<Vec<_>>();
    if failures.is_empty() {
        Ok(cases.len())
    } else {
        Err(format!(
            "{} of {} tests failed\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        ))
    }
}

pub(super) fn run(args: &[&str]) -> Result<i32, String> {
    if let ["--run-case", file, name] = args {
        return child(file, name, None);
    }
    if let ["--run-case", file, name, "--overlay", target, staged] = args {
        return child(
            file,
            name,
            Some(&modules::Overlay {
                target: (*target).into(),
                staged: (*staged).into(),
            }),
        );
    }
    let json = args.contains(&"--json");
    let cases = match suite(args, None) {
        Ok(cases) => cases,
        Err(e) if json => {
            println!(r#"{{"ok":false,"error":"{}","tests":[]}}"#, escape(&e));
            return Ok(1);
        }
        Err(e) => return Err(e),
    };
    let failed = cases.iter().filter(|c| c.error.is_some()).count();
    if args.contains(&"--list") {
        if json {
            let mut tests = Vec::new();
            let mut errors = Vec::new();
            for c in cases {
                match c.error {
                    Some(e) => errors.push(format!(r#""{}""#, escape(&e))),
                    None => tests.push(format!(
                        r#"{{"file":"{}","name":"{}"}}"#,
                        escape(&c.file),
                        escape(&c.name)
                    )),
                }
            }
            println!(
                r#"{{"ok":{},"tests":[{}],"errors":[{}]}}"#,
                failed == 0,
                tests.join(","),
                errors.join(",")
            );
        } else {
            for c in cases {
                match c.error {
                    Some(e) => eprintln!("{e}"),
                    None => println!("{}::{}", c.file, c.name),
                }
            }
        }
        return Ok(i32::from(failed != 0));
    }
    let passed = cases.len() - failed;
    if json {
        let rows = cases
            .iter()
            .map(|c| {
                let message = c
                    .error
                    .as_deref()
                    .map(|e| format!(r#""{}""#, escape(e)))
                    .unwrap_or_else(|| "null".into());
                format!(
                    r#"{{"file":"{}","name":"{}","ok":{},"error":{message}}}"#,
                    escape(&c.file),
                    escape(&c.name),
                    c.error.is_none()
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        println!(
            r#"{{"ok":{},"passed":{passed},"failed":{failed},"tests":[{rows}]}}"#,
            failed == 0
        );
    } else {
        for c in cases {
            match c.error {
                Some(e) => println!("FAIL {}::{}\n  {e}", c.file, c.name),
                None => println!("ok   {}::{}", c.file, c.name),
            }
        }
        println!("{passed} passed, {failed} failed");
    }
    Ok(i32::from(failed != 0))
}
