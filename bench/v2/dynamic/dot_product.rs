// Sang wraps signed 64-bit arithmetic; rustc -O disables overflow checks, so the
// arithmetic already wraps, and the wrapping_* calls state that requirement
// instead of relying on it.
fn dot(a: &[i64], b: &[i64]) -> i64 {
    let mut sum: i64 = 0;
    for i in 0..a.len() {
        sum = sum.wrapping_add(a[i].wrapping_mul(b[i]));
    }
    sum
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
    // `next` above already rejected a negative count; rustc compiles these files
    // without Cargo, so the casts stay on the edition-2015 path that `as`
    // supports.
    let length = n as usize;
    let mut a = vec![0i64; length];
    let mut b = vec![0i64; length];
    for i in 0..length {
        let position = i as i64;
        a[i] = position.wrapping_add(seed) % 17;
        b[i] = position.wrapping_mul(3).wrapping_add(seed) % 23;
    }
    println!("{}", dot(&a, &b));
}
