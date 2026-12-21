//! Shared JIT and standalone buffer ABI. The owning Sang frame reserves a
//! stable descriptor for each allocation site. Growth replaces the payload,
//! so saved owner values, call-scoped borrows and the cleanup all stay valid.
use super::{buffer_alloc_zeroed, buffer_free_mem, runtime_exit};
use core::ptr;

#[repr(C)]
pub(crate) struct Buffer {
    pub(crate) len: i64,
    pub(crate) data: *mut i64,
    pub(crate) capacity: i64,
}

// Keep the v2 size limit (one length word plus the payload must fit in
// isize::MAX bytes) even though the descriptor now lives separately.
const MAX_CAPACITY: i64 = isize::MAX as i64 / 8 - 1;
const _: () = assert!(core::mem::size_of::<Buffer>() == 24);

fn allocate(capacity: i64) -> *mut i64 {
    if !(0..=MAX_CAPACITY).contains(&capacity) {
        runtime_exit("invalid buffer size");
    }
    if capacity == 0 {
        return ptr::null_mut();
    }
    let p = buffer_alloc_zeroed(capacity as usize * 8).cast::<i64>();
    if p.is_null() {
        runtime_exit("buffer allocation failed");
    }
    p
}

// Byte payloads reuse the i64 descriptor but are sized and freed in bytes.
// Requests round up to a multiple of eight to match the allocators' contract.
const MAX_BYTE_CAPACITY: i64 = isize::MAX as i64 - 8;

fn byte_size(capacity: i64) -> usize {
    (capacity as usize + 7) & !7
}

fn allocate_bytes(capacity: i64) -> *mut i64 {
    if !(0..=MAX_BYTE_CAPACITY).contains(&capacity) {
        runtime_exit("invalid buffer size");
    }
    if capacity == 0 {
        return ptr::null_mut();
    }
    let p = buffer_alloc_zeroed(byte_size(capacity)).cast::<i64>();
    if p.is_null() {
        runtime_exit("buffer allocation failed");
    }
    p
}

impl Buffer {
    fn release(&mut self) {
        if self.capacity != 0 {
            buffer_free_mem(self.data.cast(), self.capacity as usize * 8);
        }
    }

    fn grow(&mut self) {
        if self.capacity == MAX_CAPACITY {
            runtime_exit("invalid buffer size");
        }
        let capacity = (self.capacity * 2).clamp(8, MAX_CAPACITY);
        let data = allocate(capacity);
        if self.len > 0 {
            // SAFETY: the old allocation contains len initialized elements
            // and the new allocation is disjoint and strictly larger.
            unsafe { ptr::copy_nonoverlapping(self.data, data, self.len as usize) };
        }
        self.release();
        self.capacity = capacity;
        self.data = data;
    }

    fn release_bytes(&mut self) {
        if self.capacity != 0 {
            buffer_free_mem(self.data.cast(), byte_size(self.capacity));
        }
    }

    fn grow_bytes(&mut self) {
        if self.capacity == MAX_BYTE_CAPACITY {
            runtime_exit("invalid buffer size");
        }
        let capacity = (self.capacity * 2).clamp(16, MAX_BYTE_CAPACITY);
        let data = allocate_bytes(capacity);
        if self.len > 0 {
            // SAFETY: the old allocation contains len initialized bytes and
            // the new allocation is disjoint and strictly larger.
            unsafe {
                ptr::copy_nonoverlapping(self.data.cast::<u8>(), data.cast(), self.len as usize)
            };
        }
        self.release_bytes();
        self.capacity = capacity;
        self.data = data;
    }

    fn byte_element(&self, index: i64) -> *mut u8 {
        if index < 0 || index >= self.len {
            runtime_exit("index out of bounds");
        }
        // SAFETY: len bounds the owner's storage or the view's extent.
        unsafe { self.data.cast::<u8>().add(index as usize) }
    }

    fn element(&self, index: i64) -> *mut i64 {
        if index < 0 || index >= self.len {
            runtime_exit("index out of bounds");
        }
        // SAFETY: len <= capacity and a nonempty buffer always has storage.
        unsafe { self.data.add(index as usize) }
    }
}

fn descriptor(raw: i64) -> *mut Buffer {
    if raw == 0 {
        runtime_exit("null buffer");
    }
    raw as *mut Buffer
}

// SAFETY for the runtime entry points: verified MIR supplies a live,
// aligned descriptor. Only a mutable owner can resize or write, and
// parallel readers are joined before the next mutation or cleanup.
#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_alloc(out: i64, len: i64, fill: i64) {
    let data = allocate(len);
    // Fresh pages are zeroed by mmap, VirtualAlloc or alloc_zeroed.
    unsafe {
        if fill != 0 {
            for i in 0..len {
                data.add(i as usize).write(fill);
            }
        }
        descriptor(out).write(Buffer {
            len,
            data,
            capacity: len,
        });
    }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_len(raw: i64) -> i64 {
    unsafe { (*descriptor(raw)).len }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_load(raw: i64, index: i64) -> i64 {
    unsafe { (*descriptor(raw)).element(index).read() }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_store(raw: i64, index: i64, value: i64) {
    unsafe { (*descriptor(raw)).element(index).write(value) }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_free(raw: i64) {
    unsafe { (*descriptor(raw)).release() }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_push(raw: i64, value: i64) -> i64 {
    let buffer = unsafe { &mut *descriptor(raw) };
    if buffer.len == buffer.capacity {
        buffer.grow();
    }
    unsafe { buffer.data.add(buffer.len as usize).write(value) };
    buffer.len += 1;
    buffer.len
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_pop(raw: i64) -> i64 {
    let buffer = unsafe { &mut *descriptor(raw) };
    if buffer.len == 0 {
        runtime_exit("pop from empty buffer");
    }
    buffer.len -= 1;
    unsafe { buffer.data.add(buffer.len as usize).read() }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_clear(raw: i64) -> i64 {
    let buffer = unsafe { &mut *descriptor(raw) };
    core::mem::replace(&mut buffer.len, 0)
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_alloc_u8(out: i64, len: i64, fill: i64) {
    let data = allocate_bytes(len);
    // SAFETY: a nonzero length has a fresh allocation of at least len bytes.
    unsafe {
        if len > 0 && fill as u8 != 0 {
            ptr::write_bytes(data.cast::<u8>(), fill as u8, len as usize);
        }
        descriptor(out).write(Buffer {
            len,
            data,
            capacity: len,
        });
    }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_load_u8(raw: i64, index: i64) -> i64 {
    unsafe { i64::from((*descriptor(raw)).byte_element(index).read()) }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_store_u8(raw: i64, index: i64, value: i64) {
    unsafe { (*descriptor(raw)).byte_element(index).write(value as u8) }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_buffer_free_u8(raw: i64) {
    unsafe { (*descriptor(raw)).release_bytes() }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_push_u8(raw: i64, value: i64) -> i64 {
    let buffer = unsafe { &mut *descriptor(raw) };
    if buffer.len == buffer.capacity {
        buffer.grow_bytes();
    }
    unsafe {
        buffer
            .data
            .cast::<u8>()
            .add(buffer.len as usize)
            .write(value as u8)
    };
    buffer.len += 1;
    buffer.len
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_pop_u8(raw: i64) -> i64 {
    let buffer = unsafe { &mut *descriptor(raw) };
    if buffer.len == 0 {
        runtime_exit("pop from empty buffer");
    }
    buffer.len -= 1;
    unsafe { i64::from(buffer.data.cast::<u8>().add(buffer.len as usize).read()) }
}

#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_clear_u8(raw: i64) -> i64 {
    sangc_v2_rt_clear(raw)
}

/// Slow path of `base[start..end]`; generated code inlines the same check.
#[no_mangle]
pub(super) extern "C" fn sangc_v2_rt_subslice(
    out: i64,
    base: i64,
    start: i64,
    end: i64,
    width: i64,
) {
    let base = unsafe { &*descriptor(base) };
    if start < 0 || end < start || end > base.len {
        runtime_exit("slice out of bounds");
    }
    // Zero capacity makes release a no-op: a view never owns its storage.
    unsafe {
        descriptor(out).write(Buffer {
            len: end - start,
            data: base
                .data
                .cast::<u8>()
                .wrapping_add((start * width) as usize)
                .cast(),
            capacity: 0,
        });
    }
}

// Raw DEFLATE (RFC 1951) decoding through the freestanding C kernel that
// build.rs compiles twice with renamed symbols. Error codes mirror the
// enum in bench/deflate/inflate_avx2.h.
const INFLATE_OK: i32 = 0;
const INFLATE_E_ARG: i64 = -8;
#[cfg(not(all(
    any(sang_inflate_aot, sang_inflate_jit),
    target_os = "linux",
    target_arch = "x86_64"
)))]
const INFLATE_E_UNSUPPORTED: i32 = -100;

#[cfg(all(
    any(sang_inflate_aot, sang_inflate_jit),
    target_os = "linux",
    target_arch = "x86_64"
))]
mod inflate_kernels {
    extern "C" {
        pub fn sang_inflate_raw_scalar(
            input: *const u8,
            input_len: usize,
            out: *mut u8,
            out_cap: usize,
            out_len: *mut usize,
        ) -> i32;
        pub fn sang_inflate_raw_avx2(
            input: *const u8,
            input_len: usize,
            out: *mut u8,
            out_cap: usize,
            out_len: *mut usize,
        ) -> i32;
    }
}

/// CPUID probe cached per process: 0 unknown, 1 no AVX2/BMI2, 2 yes. CPUID
/// never faults, so pre-AVX2 CPUs take the scalar kernel without SIGILL.
#[cfg(all(
    any(sang_inflate_aot, sang_inflate_jit),
    target_os = "linux",
    target_arch = "x86_64"
))]
fn avx2_bmi2_available() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let available = super::cpu::has_avx2_bmi2();
            CACHE.store(u8::from(available) + 1, Ordering::Relaxed);
            available
        }
    }
}

fn inflate_kernel(
    input: *const u8,
    input_len: usize,
    out: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    #[cfg(all(
        any(sang_inflate_aot, sang_inflate_jit),
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    unsafe {
        if avx2_bmi2_available() {
            inflate_kernels::sang_inflate_raw_avx2(input, input_len, out, out_cap, out_len)
        } else {
            inflate_kernels::sang_inflate_raw_scalar(input, input_len, out, out_cap, out_len)
        }
    }
    #[cfg(not(all(
        any(sang_inflate_aot, sang_inflate_jit),
        target_os = "linux",
        target_arch = "x86_64"
    )))]
    {
        let _ = (input, input_len, out, out_cap, out_len);
        INFLATE_E_UNSUPPORTED
    }
}

/// Decodes one raw DEFLATE stream from the `src` view into the owned `dst`
/// bytes buffer. Returns the decoded length and sets `dst.len` to it, or
/// returns the kernel's negative error code and resets `dst.len` to zero.
pub(super) fn inflate_raw(src: i64, dst: i64) -> i64 {
    if src == 0 || dst == 0 {
        return INFLATE_E_ARG;
    }
    // SAFETY: generated code passes live descriptors; `dst` is a verified
    // mutable owner, never a read-only view.
    let (src, dst) = unsafe { (&*(src as *const Buffer), &mut *(dst as *mut Buffer)) };
    // A view has zero capacity with a nonzero length; owners never do.
    if src.len < 0 || dst.capacity < 0 || (dst.capacity == 0 && dst.len > 0) {
        return INFLATE_E_ARG;
    }
    let mut out_len = 0usize;
    let code = inflate_kernel(
        src.data.cast::<u8>(),
        src.len as usize,
        dst.data.cast::<u8>(),
        dst.capacity as usize,
        &mut out_len,
    );
    if code == INFLATE_OK {
        dst.len = out_len as i64;
        out_len as i64
    } else {
        dst.len = 0;
        i64::from(code)
    }
}
