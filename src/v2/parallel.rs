//! Shared JIT and standalone partitioning. Each job is joined before the
//! caller may mutate its input buffer or release the compiled callback.
pub(super) const MAX_WORKERS: usize = 64;
pub(super) const STACK_SIZE: usize = 8 * 1024 * 1024;
pub(super) const WORKERS_ERROR: &str = "parallel worker count must be in 1..=64";
pub(super) type Reduce = extern "C" fn(i64, i64, i64, i64) -> i64;

#[derive(Clone, Copy)]
pub(super) struct Job {
    start: i64,
    end: i64,
    data: i64,
    reduce: Reduce,
    fuel: i64,
}

impl Job {
    pub(super) fn range(start: i64, end: i64, reduce: Reduce, fuel: i64) -> Self {
        Self {
            start,
            end,
            data: 0,
            reduce,
            fuel,
        }
    }

    /// SAFETY: data is a live buffer containing len elements. The header
    /// and payload must stay immutable until all pieces have completed.
    pub(super) unsafe fn buffer(data: i64, len: i64, reduce: Reduce, fuel: i64) -> Self {
        Self {
            start: 0,
            end: len,
            data,
            reduce,
            fuel,
        }
    }

    /// SAFETY: data is a live buffer whose header and payload stay immutable
    /// until all pieces have completed.
    pub(super) unsafe fn range_with(
        start: i64,
        end: i64,
        data: i64,
        reduce: Reduce,
        fuel: i64,
    ) -> Self {
        Self {
            start,
            end,
            data,
            reduce,
            fuel,
        }
    }

    pub(super) fn parts(self, requested: i64) -> Result<impl Iterator<Item = Self>, &'static str> {
        if !(1..=MAX_WORKERS as i64).contains(&requested) {
            return Err(WORKERS_ERROR);
        }
        // A signed half-open range can contain up to u64::MAX values.
        let len = if self.end > self.start {
            self.end.wrapping_sub(self.start) as u64
        } else {
            0
        };
        let count = len.min(requested as u64);
        let mut cursor = self.start;
        Ok((0..count).map(move |slot| {
            let width = len / count + u64::from(slot < len % count);
            let start = cursor;
            cursor = cursor.wrapping_add(width as i64);
            Self {
                start,
                end: cursor,
                ..self
            }
        }))
    }

    pub(super) fn run(self) -> i64 {
        (self.reduce)(self.start, self.end, self.data, self.fuel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern "C" fn identity(x: i64, _: i64, _: i64, _: i64) -> i64 {
        x
    }

    #[test]
    fn full_signed_width_splits_without_overflow_or_empty_jobs() {
        for (start, end) in [
            (i64::MIN, i64::MAX),
            (-7, 12),
            (0, 1),
            (1, 0),
            (i64::MIN, i64::MIN + 23),
            (i64::MAX - 3, i64::MAX),
            (0, 0),
        ] {
            for n in 1..=64 {
                let bits = Job::range(start, end, identity, 0).parts(n).unwrap();
                let mut cursor = start;
                let mut total = 0;
                let len = (end as i128 - start as i128).max(0);
                let count = len.min(n as i128);
                for part in bits {
                    assert_eq!(part.start, cursor);
                    let width = part.end as i128 - cursor as i128;
                    assert!(width > 0 && (width == len / count || width == len / count + 1));
                    cursor = part.end;
                    total += 1;
                }
                assert_eq!(total, count);
                assert_eq!(cursor, end.max(start));
            }
        }
    }
}
