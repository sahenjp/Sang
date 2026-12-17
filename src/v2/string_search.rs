//! Shared by the JIT and the freestanding runtime. Sang strings can contain
//! partial UTF-8 sequences after slicing. Always compare bytes.
use super::cstr_bytes;

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_starts_with(text: *const u8, prefix: *const u8) -> i64 {
    // Avoid scanning the rest of a long input for a short prefix. A matched
    // nonzero byte guarantees both pointers can advance to the next byte.
    unsafe {
        let mut i = 0;
        while *prefix.add(i) != 0 {
            if *text.add(i) != *prefix.add(i) {
                return 0;
            }
            i += 1;
        }
    }
    1
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_ends_with(text: *const u8, suffix: *const u8) -> i64 {
    unsafe { i64::from(cstr_bytes(text).ends_with(cstr_bytes(suffix))) }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_find(text: *const u8, pattern: *const u8) -> i64 {
    let (bytes, needle) = unsafe { (cstr_bytes(text), cstr_bytes(pattern)) };
    find(bytes, needle).map_or(-1, |index| index as i64)
}

// Maximal suffix in one of the two byte orders, and its shortest period.
// Keep suffix positions one past the conventional -1 sentinel.
fn maximal_suffix(pattern: &[u8], reverse: bool) -> Option<(usize, usize)> {
    let (mut best, mut candidate, mut offset, mut period) = (0, 1, 0, 1);
    while candidate + offset < pattern.len() {
        let a = *pattern.get(best + offset)?;
        let b = *pattern.get(candidate + offset)?;
        if a == b {
            offset += 1;
            if offset == period {
                candidate += period;
                offset = 0;
            }
        } else if (a < b) != reverse {
            best = candidate;
            candidate += 1;
            offset = 0;
            period = 1;
        } else {
            candidate += offset + 1;
            offset = 0;
            period = candidate - best;
        }
    }
    Some((best, period))
}

#[inline]
fn memchr_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is guaranteed on all x86_64 targets.
        use core::arch::x86_64::{
            __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
        };
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let mut i = 0;
        if len >= 16 {
            unsafe {
                let target = _mm_set1_epi8(needle as i8);
                while i + 16 <= len {
                    let chunk = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, target)) as u32;
                    if mask != 0 {
                        return Some(i + mask.trailing_zeros() as usize);
                    }
                    i += 16;
                }
                if i < len {
                    let tail_start = len - 16;
                    let chunk = _mm_loadu_si128(ptr.add(tail_start) as *const __m128i);
                    let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(chunk, target)) as u32;
                    if mask != 0 {
                        return Some(tail_start + mask.trailing_zeros() as usize);
                    }
                }
                return None;
            }
        }
        while i < len {
            if unsafe { *ptr.add(i) } == needle {
                return Some(i);
            }
            i += 1;
        }
        None
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        haystack.iter().position(|&b| b == needle)
    }
}

fn find(text: &[u8], pattern: &[u8]) -> Option<usize> {
    let n = pattern.len();
    let last = text.len().checked_sub(n)?;
    match pattern {
        [] => return Some(0),
        [byte] => return memchr_byte(text, *byte),
        [first, rest @ ..] if n <= 8 => {
            let mut pos = 0;
            while pos <= last {
                let rel = memchr_byte(text.get(pos..=last)?, *first)?;
                pos += rel;
                if text.get(pos + 1..pos + n)? == rest {
                    return Some(pos);
                }
                pos += 1;
            }
            return None;
        }
        _ => {}
    }
    // Crochemore-Perrin Two-Way search. The later of the two maximal
    // suffixes gives a critical split. Match its right side first.
    let forward = maximal_suffix(pattern, false)?;
    let reverse = maximal_suffix(pattern, true)?;
    let (split, period) = if forward.0 >= reverse.0 {
        forward
    } else {
        reverse
    };
    let (shift, overlap) = if pattern.get(..split)? == pattern.get(period..period + split)? {
        (period, n - period)
    } else {
        (split.max(n - split) + 1, 0)
    };
    let split_byte = *pattern.get(split)?;
    let (mut start, mut known) = (0, 0);
    while start <= last {
        if known == 0 {
            let rel = memchr_byte(text.get(start + split..=last + split)?, split_byte)?;
            start += rel;
        }
        let mut i = split.max(known);
        while i < n && pattern.get(i)? == text.get(start + i)? {
            i += 1;
        }
        if i < n {
            start += i - split + 1;
            known = 0;
            continue;
        }
        let mut left = split;
        while left > known && pattern.get(left - 1)? == text.get(start + left - 1)? {
            left -= 1;
        }
        if left <= known {
            return Some(start);
        }
        // For a periodic pattern, this prefix of the next window is proven.
        start += shift;
        known = overlap;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::find;

    #[test]
    fn two_way_matches_naive_search_on_periodic_and_random_bytes() {
        let mut seed = 17u64;
        for size in 9..=96 {
            for alphabet in [1, 2, 3, 7, 256] {
                let mut next = || {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) % alphabet) as u8
                };
                let mut text: Vec<_> = (0..size * 5).map(|_| next()).collect();
                for period in 1..=size {
                    let mut pattern = text[..size].to_vec();
                    for i in period..size {
                        pattern[i] = pattern[i % period];
                    }
                    let start = (period * 71) % (text.len() - size + 1);
                    text[start..start + size].copy_from_slice(&pattern);
                    for _ in 0..2 {
                        assert_eq!(
                            find(&text, &pattern),
                            text.windows(size).position(|s| s == pattern)
                        );
                        pattern[period - 1] ^= 1;
                    }
                }
            }
        }
    }
}
