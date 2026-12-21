#![no_std]
#![forbid(unsafe_code)]

/// Rounds up to a nonzero power of two, rejecting overflow.
// src/v2/linker.rs:192 and src/v2/runtime_freestanding.rs:371
pub fn align_up(value: u64, align: u64) -> Option<u64> {
    if !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    Some(value.checked_add(mask)? & !mask)
}

/// Checks signed relocation widths from 1 through 64 bits.
// src/v2/linker.rs:233,755
pub fn fits_signed_bits(value: i64, bits: u8) -> bool {
    if !(1..=64).contains(&bits) {
        return false;
    }
    let max = i64::MAX >> (64 - bits);
    (-max - 1..=max).contains(&value)
}

/// Checks unsigned relocation widths from 1 through 64 bits.
// src/v2/linker.rs:233,762
pub fn fits_unsigned_bits(value: u64, bits: u8) -> bool {
    (1..=64).contains(&bits) && value <= u64::MAX >> (64 - bits)
}

/// Checks a zero- to eight-byte write, allowing empty writes at the end.
// src/v2/linker.rs:200,772
pub fn patch_bounds_ok(section_len: usize, offset: u64, width: usize) -> bool {
    width <= 8 && width <= section_len && offset <= (section_len - width) as u64
}

/// Returns payload bytes before allocator limits or header overhead.
// src/v2/buffer.rs:16,26 and src/v2/runtime_freestanding.rs:1102
pub fn alloc_size_bytes(count: i64, elem_size: usize) -> Option<usize> {
    usize::try_from(count).ok()?.checked_mul(elem_size)
}

/// Returns the Linux slab class and payload capacity without the header.
// src/v2/runtime_freestanding.rs:500,520,586
pub fn slab_class_for(size: usize) -> Option<(usize, usize)> {
    let class = match size {
        0..=32 => 0,
        33..=64 => 1,
        65..=128 => 2,
        129..=256 => 3,
        257..=512 => 4,
        513..=1024 => 5,
        1025..=2048 => 6,
        _ => return None,
    };
    Some((class, 32 << class))
}

#[cfg(test)]
mod tests;
