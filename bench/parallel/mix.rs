use std::thread;

#[cfg(composed)]
fn mix(state: i64) -> i64 {
    // For the validated input interval every product fits in i64.
    const COEFFICIENTS: (i64, i64) = {
        let (mut a, mut b, mut step) = (1, 0, 0);
        while step < 8 {
            a = a * 48271 % 2147483647;
            b = (b * 48271 + step) % 2147483647;
            step += 1;
        }
        (a, b)
    };
    (state * COEFFICIENTS.0 + COEFFICIENTS.1) % 2147483647
}

#[cfg(scramble)]
fn mix(mut state: i64) -> i64 {
    for _ in 0..8 {
        state = ((state * 1664525 + 1013904223) ^ (state / 128)) & 2147483647;
    }
    state
}

#[cfg(not(any(composed, scramble)))]
fn mix(mut state: i64) -> i64 {
    for step in 0..8 {
        state = (state * 48271 + step) % 2147483647;
    }
    state
}

fn main() {
    let mut args = std::env::args().skip(1);
    let n: i64 = args.next().unwrap().parse().unwrap();
    let workers: i64 = args.next().unwrap().parse().unwrap();
    assert!((0..=10_000_000).contains(&n) && (1..=64).contains(&workers));
    let count = n.min(workers);
    let run = |slot: i64| {
        let start = n / count * slot + slot.min(n % count);
        let end = start + n / count + i64::from(slot < n % count);
        (start..end).map(mix).sum::<i64>()
    };
    let total = thread::scope(|scope| {
        let handles: Vec<_> = (1..count)
            .map(|slot| scope.spawn(move || run(slot)))
            .collect();
        let first = if count == 0 { 0 } else { run(0) };
        first + handles.into_iter().map(|h| h.join().unwrap()).sum::<i64>()
    });
    println!("{total}");
}
