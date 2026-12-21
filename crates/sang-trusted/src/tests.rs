use super::*;

const EDGES: [u64; 8] = [
    0,
    1,
    2,
    u32::MAX as u64,
    i64::MAX as u64,
    1 << 63,
    u64::MAX - 1,
    u64::MAX,
];

#[test]
fn alignment_matches_wide_division() {
    for invalid in [0, 3, 6, 4095, u64::MAX] {
        assert_eq!(align_up(0, invalid), None);
        assert_eq!(align_up(u64::MAX, invalid), None);
    }
    for shift in 0..64 {
        let a = 1u64 << shift;
        let last = u64::MAX - (a - 1);
        for v in EDGES
            .into_iter()
            .chain([a - 1, a, a + 1, last, last.saturating_add(1)])
        {
            let wide = u128::from(v).div_ceil(a.into()) * u128::from(a);
            assert_eq!(align_up(v, a), u64::try_from(wide).ok(), "v={v} a={a}");
        }
    }
}

#[test]
fn relocation_ranges_match_wide_limits() {
    for bits in 0..=u8::MAX {
        let valid = (1..=64).contains(&bits);
        let limit = 1i128 << bits.min(64);
        let half = limit / 2;
        let boundaries = [-half - 1, -half, -1, 0, half - 1, half, limit - 1, limit];
        for v in EDGES
            .into_iter()
            .map(i128::from)
            .chain(boundaries)
            .chain([i128::from(i64::MIN)])
        {
            if let Ok(x) = i64::try_from(v) {
                assert_eq!(
                    fits_signed_bits(x, bits),
                    valid && (-half..half).contains(&v),
                    "signed {x} at {bits}"
                );
            }
            if let Ok(x) = u64::try_from(v) {
                assert_eq!(
                    fits_unsigned_bits(x, bits),
                    valid && v < limit,
                    "unsigned {x} at {bits}"
                );
            }
        }
    }
}

#[test]
fn patch_matches_wide_end_offset() {
    for len in [0, 1, 7, 8, 9, 16, usize::MAX] {
        for start in EDGES
            .into_iter()
            .chain([7, 8, 9, u64::MAX - 8, u64::MAX - 7])
        {
            for width in (0..=9).chain([usize::MAX]) {
                let end = u128::from(start) + width as u128;
                assert_eq!(
                    patch_bounds_ok(len, start, width),
                    width <= 8 && end <= len as u128,
                    "len={len} start={start} width={width}"
                );
            }
        }
    }
}

#[test]
fn allocation_matches_wide_product() {
    for elem in [0, 1, 2, 3, 8, 16, 4096, usize::MAX] {
        let last = (usize::MAX / elem.max(1)).min(i64::MAX as usize) as i64;
        for count in [
            i64::MIN,
            -1,
            0,
            1,
            2,
            last,
            last.saturating_add(1),
            i64::MAX,
        ] {
            let expected = usize::try_from(count)
                .ok()
                .and_then(|n| usize::try_from(n as u128 * elem as u128).ok());
            assert_eq!(
                alloc_size_bytes(count, elem),
                expected,
                "count={count} elem={elem}"
            );
        }
    }
}

#[test]
fn buffer_limit_preserves_space_for_one_length_word() {
    // src/v2/buffer.rs:14-16
    let limit = isize::MAX as i64 / 8 - 1;
    let payload = alloc_size_bytes(limit, 8).unwrap();
    assert!(payload + 8 <= isize::MAX as usize);
    assert!(payload + 16 > isize::MAX as usize);
}

#[test]
fn every_slab_payload_uses_the_smallest_fitting_class() {
    let caps = [32, 64, 128, 256, 512, 1024, 2048];
    for size in (0..=2049).chain([usize::MAX]) {
        let expected = caps.into_iter().enumerate().find(|&(_, cap)| cap >= size);
        assert_eq!(slab_class_for(size), expected, "size={size}");
    }
}
