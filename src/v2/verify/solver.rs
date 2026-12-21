use super::Result;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_OUTPUT: u64 = 1024 * 1024;

/// Returns None only for a single clean unsat response.
pub(super) fn solve(script: &str, bad: &str, names: &[String]) -> Result<Option<Vec<i64>>> {
    let request = format!("{script}(assert {bad})\n(check-sat)\n");
    let model = format!("(get-value ({}))\n", names.join(" "));
    let ask = !names.is_empty();
    let deadline = Instant::now() + TIMEOUT;
    let mut child = Command::new("z3")
        .args(["-smt2", "-in"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start z3: {e}"))?;
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap().take(MAX_OUTPUT + 1));
    let mut errors = child.stderr.take().unwrap();
    // The deadline must cover blocked pipe writes, partial replies and process exit.
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let reply = (|| -> std::io::Result<_> {
            input.write_all(request.as_bytes())?;
            let mut text = String::new();
            output.read_line(&mut text)?;
            if ask && text.trim() == "sat" {
                input.write_all(model.as_bytes())?;
            }
            drop(input);
            output.read_to_string(&mut text)?;
            let mut byte = [0];
            Ok((text, errors.read(&mut byte)?))
        })();
        let _ = tx.send(reply);
    });
    let result = (|| {
        let (text, errors) = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "z3 timeout or pipe failure")?
            .map_err(|e| format!("z3 I/O: {e}"))?;
        loop {
            if Instant::now() >= deadline {
                return Err("z3 timeout".into());
            }
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                if !status.success() || errors != 0 || text.len() as u64 > MAX_OUTPUT {
                    return Err("z3 failed or produced unexpected output".into());
                }
                return parse(&text, names);
            }
            thread::sleep(Duration::from_millis(2));
        }
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

fn parse(text: &str, names: &[String]) -> Result<Option<Vec<i64>>> {
    match text.trim() {
        "unsat" => return Ok(None),
        "unknown" => return Err("z3 returned unknown".into()),
        "sat" if names.is_empty() => return Ok(Some(Vec::new())),
        _ => {}
    }
    let tokens = text.replace('(', " ( ").replace(')', " ) ");
    let mut tokens = tokens.split_ascii_whitespace();
    let err = "invalid z3 response";
    if names.is_empty() || tokens.next() != Some("sat") || tokens.next() != Some("(") {
        return Err(err.into());
    }
    let mut values = Vec::new();
    for name in names {
        if tokens.next() != Some("(") || tokens.next() != Some(name) {
            return Err(err.into());
        }
        let hex = tokens
            .next()
            .and_then(|s| s.strip_prefix("#x"))
            .ok_or(err)?;
        if hex.len() != 16
            || !hex.bytes().all(|b| b.is_ascii_hexdigit())
            || tokens.next() != Some(")")
        {
            return Err(err.into());
        }
        values.push(u64::from_str_radix(hex, 16).map_err(|_| err)? as i64);
    }
    if tokens.next() != Some(")") || tokens.next().is_some() {
        return Err(err.into());
    }
    Ok(Some(values))
}
