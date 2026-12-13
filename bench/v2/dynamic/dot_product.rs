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
    let mut next = || -> i64 {
        arguments
            .next()
            .expect("missing integer argument")
            .parse()
            .expect("invalid integer argument")
    };
    let n = next();
    let seed = next();
    // run.py never passes a negative length; rustc compiles these files without
    // Cargo, so the casts stay on the edition-2015 path that `as` supports.
    assert!(n >= 0, "invalid length");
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
