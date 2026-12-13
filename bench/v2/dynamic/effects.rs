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
    let mut next = || -> i64 {
        arguments
            .next()
            .expect("missing integer argument")
            .parse()
            .expect("invalid integer argument")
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
