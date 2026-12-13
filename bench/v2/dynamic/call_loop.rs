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
    let mut next = || -> i64 {
        arguments
            .next()
            .expect("missing integer argument")
            .parse()
            .expect("invalid integer argument")
    };
    let n = next();
    let seed = next();
    let mut total: i64 = 0;
    for i in 0..n {
        total = total.wrapping_add(mix(i.wrapping_add(seed), seed));
    }
    println!("{total}");
}
