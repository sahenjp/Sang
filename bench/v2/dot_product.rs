fn dot(a: &[i64], b: &[i64]) -> i64 {
    let mut sum: i64 = 0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn main() {
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let mut a = vec![0i64; n];
    let mut b = vec![0i64; n];
    for i in 0..n {
        a[i] = (i % 17) as i64;
        b[i] = (i % 23) as i64;
    }
    println!("{}", dot(&a, &b));
}
