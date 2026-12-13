// The hand-written equivalent of one `perform Counter::bump(1)` with a handler
// that resumes: the caller's state lives in `total` and the operation returns
// the resumed value directly.
fn bump(n: i64, total: &mut i64) -> i64 {
    *total += n;
    *total
}

fn main() {
    let mut total: i64 = 0;
    for _ in 0..1_000_000 {
        bump(1, &mut total);
    }
    println!("{total}");
}
