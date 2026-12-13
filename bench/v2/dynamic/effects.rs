// The hand-written equivalent of the two `perform`s in one `step` call: the
// `State` handler keeps the state in `total`, `get` resumes with it, and `set`
// stores the new state and resumes with 0.
fn step(n: i64, k: i64, total: &mut i64) -> i64 {
    let current = *total;
    *total = current.wrapping_add(n) % k;
    *total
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
    let k = seed % 50 + 50;
    let mut total: i64 = seed;
    for i in 0..n {
        step(i + 1, k, &mut total);
    }
    println!("{total}");
}
