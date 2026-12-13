use sangc::{check, lexer::lex, parser::parse, Res};
use std::{
    fmt::Write as _,
    fs::{self, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
};

fn quoted(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => write!(&mut out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn check_json(file: &str) -> i32 {
    let result = fs::read_to_string(file)
        .map_err(|e| e.to_string())
        .and_then(|src| check(&src));
    let Err(error) = result else {
        println!(r#"{{"ok":true,"diagnostics":[]}}"#);
        return 0;
    };
    let mut line = None;
    let mut message = error.as_str();
    // Nested blocks currently prefix errors with each enclosing line.
    while let Some((number, rest)) = message
        .strip_prefix("line ")
        .and_then(|s| s.split_once(": "))
    {
        let Ok(number) = number.parse::<usize>() else {
            break;
        };
        line = Some(number);
        message = rest;
    }
    println!(
        r#"{{"ok":false,"diagnostics":[{{"severity":"error","file":{},"line":{},"message":{}}}]}}"#,
        quoted(file),
        line.map_or_else(|| "null".into(), |n| n.to_string()),
        quoted(message)
    );
    1
}

// Use physical lines so source outside the function (including comments and
// CRLFs) stays byte-identical. Even a broken body can be replaced.
fn span(source: &str, name: &str) -> Res<Range<usize>> {
    let mut offset = 0;
    let mut found: Option<Range<usize>> = None;
    let mut in_target = false;
    for raw in source.split_inclusive('\n') {
        let line = raw.trim_end_matches(['\r', '\n']);
        let end = offset + line.len();
        if !line.trim().is_empty() {
            if !line.starts_with(' ') && !line.starts_with('#') {
                in_target = false;
                if line.starts_with("fn")
                    && lex(line)?.first().is_some_and(|l| {
                        l.tokens[0] == "fn" && l.tokens.get(1).is_some_and(|n| n == name)
                    })
                {
                    if found.is_some() {
                        return Err(format!("duplicate function {name}"));
                    }
                    found = Some(offset..end);
                    in_target = true;
                }
            } else if in_target && line.starts_with(' ') {
                found.as_mut().unwrap().end = end;
            }
        }
        offset += raw.len();
    }
    found.ok_or_else(|| format!("unknown function {name}"))
}

pub fn patch(path: &str, name: &str, code: &str) -> Res<i32> {
    let functions = parse(lex(code)?)?;
    if functions.len() != 1 || functions[0].name != name {
        return Err(format!("expected exactly one fn {name}"));
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.lock().map_err(|e| e.to_string())?;
    let mut source = String::new();
    file.read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    let range = span(&source, name)?;
    let mut replacement = code.trim_matches(['\r', '\n']).replace("\r\n", "\n");
    if source[range.start..]
        .split_once('\n')
        .is_some_and(|(header, _)| header.ends_with('\r'))
    {
        replacement = replacement.replace('\n', "\r\n");
    }
    let mut candidate = source.clone();
    candidate.replace_range(range.clone(), &replacement);
    check(&candidate)?;
    if source == candidate {
        return Ok(0);
    }
    // Only relocate the trailing bytes if the replacement changes length.
    let mut update = |text: &str| -> io::Result<()> {
        file.seek(SeekFrom::Start(range.start as u64))?;
        if candidate.len() == source.len() {
            file.write_all(&text.as_bytes()[range.clone()])?;
        } else {
            file.write_all(&text.as_bytes()[range.start..])?;
            file.set_len(text.len() as u64)?;
        }
        file.sync_data()
    };
    if let Err(error) = update(&candidate) {
        update(&source).map_err(|restore| format!("{error}, restore failed: {restore}"))?;
        return Err(error.to_string());
    }
    Ok(0)
}
