fn dot(a: &[i64], b: &[i64]) -> i64 {
    let mut sum = 0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn main() {
    let n = 10000000;
    let mut a = vec![0; n];
    let mut b = vec![0; n];
    for i in 0..n {
        a[i] = (i % 17) as i64;
        b[i] = (i % 23) as i64;
    }
    println!("{}", dot(&a, &b));
}
