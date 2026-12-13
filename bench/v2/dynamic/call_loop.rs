// Sang wraps signed 64-bit arithmetic; rustc -O disables overflow checks, so the
// arithmetic already wraps, and the wrapping_* calls state that requirement
// instead of relying on it.
fn inc(x: i64) -> i64 {
    x.wrapping_add(1)
}

fn twice(x: i64) -> i64 {
    inc(inc(x))
}

fn mix(x: i64, k: i64) -> i64 {
    twice(x).wrapping_mul(3).wrapping_add(k)
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    // The driver never passes a negative argument and the suite depends on that:
    // `arg(n)` in Sang accepts a sign while Python's `%` is not the C-family
    // remainder, so a negative value has no single meaning across the three
    // implementations. Reject one here instead of diverging silently.
    let mut next = || -> i64 {
        let text = arguments.next().expect("missing integer argument");
        match text.parse::<i64>() {
            Ok(value) if value >= 0 => value,
            _ => {
                eprintln!("invalid integer argument: {text}");
                std::process::exit(1);
            }
        }
    };
    let n = next();
    let seed = next();
    let mut total: i64 = 0;
    for i in 0..n {
        total = total.wrapping_add(mix(i.wrapping_add(seed), seed));
    }
    println!("{total}");
}
