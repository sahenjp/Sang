mod tooling;
use sangc::Res;
use std::{
    env, fs,
    path::PathBuf,
    process::{self, Command},
};
const USAGE: &str = "usage: sangc build FILE -o OUTPUT [--fast-math] | run FILE [--fast-math] | check [--json] FILE | patch FILE --fn NAME --code CODE | v2 run FILE | v2 verify FILE [--json] [--opt-check] | v2 check [--lib] FILE [--canonical] | v2 build [--json] [--native] [-g|--debug] [--target linux-x86_64|windows-x86_64] FILE -o OUTPUT [--canonical] | v2 fmt FILE | v2 inspect FILE [--fn NAME] [--json|--brief] | v2 patch [--json|--brief] [--test] [--write] FILE ID REV EXPR | v2 patch [--json|--brief] [--test] [--write] FILE --batch JSON_OR_PATH | --version";
struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn cli() -> Res<i32> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if let Some(result) = sangc::v2::cli::project::dispatch(&args) {
        return result;
    }
    if args.first().map(String::as_str) == Some("v2") {
        return sangc::v2::cli::run(&args[1..]);
    }
    let fast_math = matches!(args.first().map(String::as_str), Some("run" | "build"))
        && args.last().is_some_and(|x| x == "--fast-math");
    if fast_math {
        args.pop();
    }
    let (file, output) = match args.as_slice() {
        [v] if v == "--version" => {
            println!("sangc {}", env!("CARGO_PKG_VERSION"));
            return Ok(0);
        }
        [v] if v == "--help" => {
            println!("{}\n", sangc::v2::cli::project::HELP);
            println!("{USAGE}");
            return Ok(0);
        }
        [cmd, flag, file] if cmd == "check" && flag == "--json" => {
            return Ok(tooling::check_json(file))
        }
        [cmd, file, flag] if cmd == "check" && flag == "--json" => {
            return Ok(tooling::check_json(file))
        }
        [cmd, file, f, name, c, code] if cmd == "patch" && f == "--fn" && c == "--code" => {
            return tooling::patch(file, name, code).map_err(|e| format!("{file}: {e}"))
        }
        [cmd, file] if cmd == "run" || cmd == "check" => (file, None),
        [cmd, file, o, path] if cmd == "build" && o == "-o" => (file, Some(PathBuf::from(path))),
        _ => return Err(USAGE.into()),
    };
    let source = fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let program = sangc::check(&source).map_err(|e| format!("{file}: {e}"))?;
    if args[0] == "check" {
        return Ok(0);
    }
    let dir = env::temp_dir().join(format!("sangc-{}", process::id()));
    fs::create_dir(&dir).map_err(|e| e.to_string())?;
    let temp = Temp(dir);
    let c = temp.0.join("main.c");
    fs::write(&c, sangc::codegen::generate(&program)).map_err(|e| e.to_string())?;
    let bin = output.unwrap_or_else(|| temp.0.join("program"));
    if bin.exists() && bin.canonicalize().ok() == fs::canonicalize(file).ok() {
        return Err("output would overwrite source".into());
    }
    let status = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args([
            "-std=c11",
            "-O3",
            "-march=native",
            "-flto",
            "-funroll-loops",
            "-fwrapv",
        ])
        .args(fast_math.then_some("-ffast-math"))
        .arg(c)
        .arg("-o")
        .arg(&bin)
        .status()
        .map_err(|e| format!("C compiler: {e}"))?;
    if !status.success() {
        return Err("C compilation failed".into());
    }
    if args[0] == "build" {
        return Ok(0);
    }
    Ok(Command::new(bin)
        .status()
        .map_err(|e| e.to_string())?
        .code()
        .unwrap_or(1))
}
fn main() {
    process::exit(cli().unwrap_or_else(|e| {
        eprintln!("{e}");
        1
    }))
}
