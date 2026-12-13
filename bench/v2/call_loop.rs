fn inc(x: i64) -> i64 {
    x + 1
}

fn twice(x: i64) -> i64 {
    inc(inc(x))
}

fn main() {
    let mut total: i64 = 0;
    for i in 0..2_000_000i64 {
        total += twice(i);
    }
    println!("{total}");
}
