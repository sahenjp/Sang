//! Freestanding Sang v2 runtime compiled to target objects by `build.rs`.
//!
//! This file is intentionally not a module of the compiler crate.  It uses no
//! Rust or C runtime services: Linux I/O and memory are direct syscalls, and
//! Windows I/O and memory use kernel32 imports supplied by the PE writer.

#![no_std]
#![no_main]
#![allow(static_mut_refs)]

use core::ffi::{c_char, c_void};
use core::panic::PanicInfo;
use core::ptr;

mod buffer;
use buffer::sangc_v2_rt_buffer_len;
use fatal_message as runtime_exit;
mod cpu;
mod parallel;
mod parallel_native;
mod string_search;

const CALL_STACK_BUDGET_BYTES: i64 = 2 * 1024 * 1024;
const STDERR_FD: i64 = 2;
const STDOUT_FD: i64 = 1;
#[cfg(target_os = "linux")]
const STDIN_FD: i64 = 0;

#[cfg(target_os = "linux")]
mod linux {
    use core::arch::global_asm;

    global_asm!(
        ".text",
        ".globl sangc_v2_start",
        ".type sangc_v2_start,@function",
        "sangc_v2_start:",
        "mov rdi, qword ptr [rsp]",
        "lea rsi, [rsp + 8]",
        "and rsp, -16",
        "call sangc_linux_entry",
        "hlt",
        ".size sangc_v2_start, . - sangc_v2_start"
    );

    pub const SYS_READ: i64 = 0;
    pub const SYS_WRITE: i64 = 1;
    pub const SYS_CLOSE: i64 = 3;
    pub const SYS_MMAP: i64 = 9;
    pub const SYS_MREMAP: i64 = 25;
    pub const SYS_MUNMAP: i64 = 11;
    pub const SYS_EXIT_GROUP: i64 = 231;
    pub const SYS_OPENAT: i64 = 257;

    #[inline]
    pub unsafe fn syscall1(number: i64, a: i64) -> i64 {
        let out: i64;
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") number => out,
                in("rdi") a,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack)
            );
        }
        out
    }

    #[inline]
    pub unsafe fn syscall3(number: i64, a: i64, b: i64, c: i64) -> i64 {
        let out: i64;
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") number => out,
                in("rdi") a,
                in("rsi") b,
                in("rdx") c,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack)
            );
        }
        out
    }

    #[inline]
    pub unsafe fn syscall6(number: i64, a: i64, b: i64, c: i64, d: i64, e: i64, f: i64) -> i64 {
        let out: i64;
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") number => out,
                in("rdi") a,
                in("rsi") b,
                in("rdx") c,
                in("r10") d,
                in("r8") e,
                in("r9") f,
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack)
            );
        }
        out
    }
}

#[cfg(target_os = "windows")]
mod windows {
    pub type Handle = isize;
    pub type Bool = i32;

    pub const STD_INPUT_HANDLE: u32 = -10i32 as u32;
    pub const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    pub const ERROR_BROKEN_PIPE: u32 = 109;
    pub const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    pub const GENERIC_READ: u32 = 0x8000_0000;
    pub const GENERIC_WRITE: u32 = 0x4000_0000;
    pub const FILE_SHARE_READ: u32 = 1;
    pub const FILE_SHARE_WRITE: u32 = 2;
    pub const OPEN_EXISTING: u32 = 3;
    pub const CREATE_ALWAYS: u32 = 2;
    pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    pub const INVALID_HANDLE_VALUE: isize = -1;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 4;
    pub const CP_UTF8: u32 = 65001;
    pub const MB_ERR_INVALID_CHARS: u32 = 8;
    pub const WC_ERR_INVALID_CHARS: u32 = 0x80;

    #[link(name = "kernel32", kind = "raw-dylib")]
    extern "C" {
        pub fn GetLastError() -> u32;
        pub fn GetStdHandle(which: u32) -> Handle;
        pub fn WriteFile(
            handle: Handle,
            data: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut u8,
        ) -> Bool;
        pub fn ReadFile(
            handle: Handle,
            data: *mut u8,
            len: u32,
            read: *mut u32,
            overlapped: *mut u8,
        ) -> Bool;
        pub fn CreateFileW(
            path: *const u16,
            access: u32,
            share: u32,
            security: *mut u8,
            creation: u32,
            attributes: u32,
            template: Handle,
        ) -> Handle;
        pub fn CloseHandle(handle: Handle) -> Bool;
        pub fn CreateThread(
            attributes: *mut u8,
            stack_size: usize,
            entry: unsafe extern "system" fn(*mut u8) -> u32,
            argument: *mut u8,
            flags: u32,
            id: *mut u32,
        ) -> Handle;
        pub fn WaitForSingleObject(handle: Handle, timeout: u32) -> u32;
        pub fn ExitProcess(code: u32) -> !;
        pub fn VirtualAlloc(
            address: *mut u8,
            size: usize,
            allocation: u32,
            protect: u32,
        ) -> *mut u8;
        pub fn VirtualFree(address: *mut u8, size: usize, free_type: u32) -> Bool;
        pub fn GetCommandLineW() -> *const u16;
        pub fn GetCurrentProcessId() -> u32;
        pub fn GetFileSizeEx(handle: Handle, file_size: *mut i64) -> Bool;
        pub fn GetProcessHeap() -> Handle;
        pub fn HeapAlloc(heap: Handle, flags: u32, bytes: usize) -> *mut u8;
        pub fn HeapReAlloc(heap: Handle, flags: u32, mem: *mut u8, bytes: usize) -> *mut u8;
        pub fn HeapFree(heap: Handle, flags: u32, mem: *mut u8) -> Bool;
        pub fn WideCharToMultiByte(
            code_page: u32,
            flags: u32,
            wide: *const u16,
            wide_len: i32,
            multi: *mut u8,
            multi_len: i32,
            default_char: *const u8,
            used_default: *mut i32,
        ) -> i32;
        pub fn MultiByteToWideChar(
            code_page: u32,
            flags: u32,
            multi: *const u8,
            multi_len: i32,
            wide: *mut u16,
            wide_len: i32,
        ) -> i32;
    }
}

extern "C" {
    fn sang_v2_main(fuel: i64) -> i64;
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    fatal_message("compiler runtime panic")
}

// LLVM is allowed to lower copies and comparisons to these freestanding C
// symbols even though the runtime never uses a C library.
#[no_mangle]
pub unsafe extern "C" fn memcpy(dest: *mut c_void, src: *const c_void, len: usize) -> *mut c_void {
    if len != 0 {
        unsafe {
            core::arch::asm!(
                "rep movsb",
                inout("rdi") dest as *mut u8 => _,
                inout("rsi") src as *const u8 => _,
                inout("rcx") len => _,
                options(nostack, preserves_flags)
            );
        }
    }
    dest
}

#[no_mangle]
pub unsafe extern "C" fn memmove(dest: *mut c_void, src: *const c_void, len: usize) -> *mut c_void {
    if len == 0 || dest as usize == src as usize {
        return dest;
    }
    let d = dest as usize;
    let s = src as usize;
    if d < s || d >= s.wrapping_add(len) {
        unsafe {
            core::arch::asm!(
                "rep movsb",
                inout("rdi") dest as *mut u8 => _,
                inout("rsi") src as *const u8 => _,
                inout("rcx") len => _,
                options(nostack, preserves_flags)
            );
        }
    } else {
        unsafe {
            core::arch::asm!(
                "std",
                "rep movsb",
                "cld",
                inout("rdi") (dest as *mut u8).add(len - 1) => _,
                inout("rsi") (src as *const u8).add(len - 1) => _,
                inout("rcx") len => _,
                options(nostack)
            );
        }
    }
    dest
}

#[no_mangle]
pub unsafe extern "C" fn memset(dest: *mut c_void, byte: i32, len: usize) -> *mut c_void {
    if len != 0 {
        unsafe {
            core::arch::asm!(
                "rep stosb",
                inout("rdi") dest as *mut u8 => _,
                in("al") byte as u8,
                inout("rcx") len => _,
                options(nostack, preserves_flags)
            );
        }
    }
    dest
}

#[no_mangle]
pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, len: usize) -> i32 {
    use core::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8};
    unsafe {
        let a = a as *const u8;
        let b = b as *const u8;
        let mut i = 0usize;
        while i + 16 <= len {
            let va = _mm_loadu_si128(a.add(i) as *const __m128i);
            let vb = _mm_loadu_si128(b.add(i) as *const __m128i);
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) as u32;
            if mask != 0xFFFF {
                let diff = (!mask).trailing_zeros() as usize;
                return i32::from(*a.add(i + diff)) - i32::from(*b.add(i + diff));
            }
            i += 16;
        }
        while i < len {
            let left = ptr::read_volatile(a.add(i));
            let right = ptr::read_volatile(b.add(i));
            if left != right {
                return i32::from(left) - i32::from(right);
            }
            i += 1;
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, len: usize) -> i32 {
    unsafe { memcmp(a, b, len) }
}

#[no_mangle]
pub unsafe extern "C" fn strlen(s: *const c_char) -> usize {
    cstr_len(s as *const u8)
}

#[no_mangle]
pub extern "C" fn abs(value: i32) -> i32 {
    value.wrapping_abs()
}

#[no_mangle]
pub extern "C" fn labs(value: i64) -> i64 {
    value.wrapping_abs()
}

#[no_mangle]
pub unsafe extern "C" fn strcmp(a: *const u8, b: *const u8) -> i32 {
    unsafe {
        let mut i = 0usize;
        loop {
            let left = *a.add(i);
            let right = *b.add(i);
            if left != right || left == 0 {
                return i32::from(left) - i32::from(right);
            }
            i += 1;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn puts(s: *const u8) -> i32 {
    flush_output();
    let len = cstr_len(s);
    if !os_write(STDOUT_FD, s, len) || !write_str(STDOUT_FD, "\n") {
        return -1;
    }
    0
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn getpid() -> i32 {
    unsafe { linux::syscall1(39, 0) as i32 }
}

#[cfg(target_os = "windows")]
#[no_mangle]
pub extern "C" fn getpid() -> i32 {
    unsafe { windows::GetCurrentProcessId() as i32 }
}

#[cfg(target_os = "linux")]
fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

#[cfg(target_os = "linux")]
fn os_alloc(size: usize) -> *mut u8 {
    use linux::*;
    let result = unsafe {
        syscall6(
            SYS_MMAP,
            0,
            size as i64,
            3,    // PROT_READ | PROT_WRITE
            0x22, // MAP_PRIVATE | MAP_ANONYMOUS
            -1,
            0,
        )
    };
    if result < 0 && result >= -4095 {
        ptr::null_mut()
    } else {
        result as *mut u8
    }
}

#[cfg(target_os = "linux")]
fn os_free(base: *mut u8, size: usize) {
    unsafe {
        linux::syscall3(linux::SYS_MUNMAP, base as i64, size as i64, 0);
    }
}

#[cfg(target_os = "windows")]
fn os_alloc(size: usize) -> *mut u8 {
    unsafe {
        windows::VirtualAlloc(
            ptr::null_mut(),
            size,
            windows::MEM_COMMIT | windows::MEM_RESERVE,
            windows::PAGE_READWRITE,
        )
    }
}

#[cfg(target_os = "windows")]
fn os_free(base: *mut u8, _size: usize) {
    unsafe {
        windows::VirtualFree(base, 0, windows::MEM_RELEASE);
    }
}

#[cfg(target_os = "linux")]
fn buffer_alloc_zeroed(size: usize) -> *mut u8 {
    if size <= SLAB_MAX_PAYLOAD {
        alloc(size)
    } else {
        os_alloc(size)
    }
}

#[cfg(target_os = "linux")]
fn buffer_free_mem(data: *mut u8, size: usize) {
    if size <= SLAB_MAX_PAYLOAD {
        free(data);
    } else {
        os_free(data, size);
    }
}

#[cfg(target_os = "windows")]
fn buffer_alloc_zeroed(size: usize) -> *mut u8 {
    os_alloc(size)
}

#[cfg(target_os = "windows")]
fn buffer_free_mem(data: *mut u8, size: usize) {
    os_free(data, size);
}

#[cfg(target_os = "windows")]
fn process_heap() -> windows::Handle {
    use core::sync::atomic::{AtomicIsize, Ordering};
    static HEAP: AtomicIsize = AtomicIsize::new(0);
    let heap = HEAP.load(Ordering::Relaxed);
    if heap != 0 {
        return heap;
    }
    let heap = unsafe { windows::GetProcessHeap() };
    if heap != 0 {
        HEAP.store(heap, Ordering::Relaxed);
    }
    heap
}

#[cfg(target_os = "linux")]
const SLAB_CHUNK_SIZE: usize = 65536;
#[cfg(target_os = "linux")]
const SLAB_MAX_PAYLOAD: usize = 2048;
#[cfg(target_os = "linux")]
const SLAB_NUM_CLASSES: usize = 7;

#[cfg(target_os = "linux")]
static SLAB_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[cfg(target_os = "linux")]
static mut SLAB_FREE_HEADS: [*mut u8; SLAB_NUM_CLASSES] = [ptr::null_mut(); SLAB_NUM_CLASSES];

#[cfg(target_os = "linux")]
#[inline]
fn slab_lock() {
    use core::sync::atomic::Ordering;
    while SLAB_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        while SLAB_LOCK.load(Ordering::Relaxed) {
            core::hint::spin_loop();
        }
    }
}

#[cfg(target_os = "linux")]
#[inline]
fn slab_unlock() {
    use core::sync::atomic::Ordering;
    SLAB_LOCK.store(false, Ordering::Release);
}

#[cfg(target_os = "linux")]
#[inline]
const fn slab_class_for_payload(size: usize) -> usize {
    if size <= 32 {
        0
    } else if size <= 64 {
        1
    } else if size <= 128 {
        2
    } else if size <= 256 {
        3
    } else if size <= 512 {
        4
    } else if size <= 1024 {
        5
    } else {
        6
    }
}

#[cfg(target_os = "linux")]
#[inline]
const fn slab_payload_cap(class: usize) -> usize {
    match class {
        0 => 32,
        1 => 64,
        2 => 128,
        3 => 256,
        4 => 512,
        5 => 1024,
        _ => 2048,
    }
}

#[cfg(target_os = "linux")]
fn slab_alloc_slot(class: usize, slot_size: usize) -> *mut u8 {
    slab_lock();
    let head_slot = unsafe { SLAB_FREE_HEADS.as_mut_ptr().add(class) };
    let head = unsafe { *head_slot };
    if !head.is_null() {
        let next = unsafe { ptr::read(head as *const *mut u8) };
        unsafe { *head_slot = next };
        slab_unlock();
        return head;
    }
    slab_unlock();

    let chunk = os_alloc(SLAB_CHUNK_SIZE);
    if chunk.is_null() {
        return ptr::null_mut();
    }
    let count = SLAB_CHUNK_SIZE / slot_size;
    if count > 1 {
        let first_free = unsafe { chunk.add(slot_size) };
        let mut i = 1usize;
        while i + 1 < count {
            unsafe {
                let curr = chunk.add(i * slot_size);
                let next = chunk.add((i + 1) * slot_size);
                ptr::write(curr as *mut *mut u8, next);
            }
            i += 1;
        }
        let last_free = unsafe { chunk.add((count - 1) * slot_size) };
        slab_lock();
        let head_slot = unsafe { SLAB_FREE_HEADS.as_mut_ptr().add(class) };
        unsafe {
            ptr::write(last_free as *mut *mut u8, *head_slot);
            *head_slot = first_free;
        }
        slab_unlock();
    }
    chunk
}

#[cfg(target_os = "linux")]
fn slab_free_slot(class: usize, base: *mut u8) {
    slab_lock();
    let head_slot = unsafe { SLAB_FREE_HEADS.as_mut_ptr().add(class) };
    unsafe {
        ptr::write(base as *mut *mut u8, *head_slot);
        *head_slot = base;
    }
    slab_unlock();
}

#[cfg(target_os = "linux")]
fn alloc_impl(size: usize, zero: bool) -> *mut u8 {
    if size <= SLAB_MAX_PAYLOAD {
        let class = slab_class_for_payload(size);
        let slot_size = slab_payload_cap(class) + 16;
        let base = slab_alloc_slot(class, slot_size);
        if base.is_null() {
            return ptr::null_mut();
        }
        unsafe {
            ptr::write(base as *mut usize, slot_size | 1);
            ptr::write((base as *mut usize).add(1), size);
            let user = base.add(16);
            if zero && size != 0 {
                memset(user as *mut c_void, 0, size);
            }
            return user;
        }
    }
    if size > isize::MAX as usize - 4096 - 16 {
        return ptr::null_mut();
    }
    let total = match align_up(size + 16, 4096) {
        total if total >= size + 16 => total,
        _ => return ptr::null_mut(),
    };
    let base = os_alloc(total);
    if base.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write(base as *mut usize, total);
        ptr::write((base as *mut usize).add(1), size);
    }
    unsafe { base.add(16) }
}

#[cfg(target_os = "linux")]
fn alloc(size: usize) -> *mut u8 {
    alloc_impl(size, true)
}

// Fresh mmap pages are already zero; this only skips the memset on reused
// slab slots, and only callers that write every byte may use it.
#[cfg(target_os = "linux")]
fn alloc_unzeroed(size: usize) -> *mut u8 {
    alloc_impl(size, false)
}

#[cfg(target_os = "windows")]
fn alloc(size: usize) -> *mut u8 {
    if size > isize::MAX as usize - 16 {
        return ptr::null_mut();
    }
    let total = size + 16;
    let heap = process_heap();
    if heap == 0 {
        return ptr::null_mut();
    }
    let base = unsafe { windows::HeapAlloc(heap, 0, total) };
    if base.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::write(base as *mut usize, total);
        ptr::write((base as *mut usize).add(1), size);
        base.add(16)
    }
}

// HeapAlloc never zeroes, so the Windows alloc is already unzeroed.
#[cfg(target_os = "windows")]
fn alloc_unzeroed(size: usize) -> *mut u8 {
    alloc(size)
}

fn allocation_base(user: *mut u8) -> (*mut u8, usize, usize) {
    unsafe {
        let base = user.sub(16);
        let words = base as *mut usize;
        (base, ptr::read(words), ptr::read(words.add(1)))
    }
}

#[cfg(target_os = "linux")]
fn free(user: *mut u8) {
    if user.is_null() {
        return;
    }
    let (base, total, _) = allocation_base(user);
    if total & 1 != 0 {
        let slot_size = total & !1;
        let class = slab_class_for_payload(slot_size.wrapping_sub(16));
        slab_free_slot(class, base);
    } else {
        os_free(base, total);
    }
}

#[cfg(target_os = "windows")]
fn free(user: *mut u8) {
    if user.is_null() {
        return;
    }
    let (base, _, _) = allocation_base(user);
    let heap = process_heap();
    if heap != 0 {
        unsafe {
            windows::HeapFree(heap, 0, base);
        }
    }
}

fn realloc(user: *mut u8, new_size: usize) -> *mut u8 {
    let (base, total, old_size) = allocation_base(user);
    if new_size <= old_size {
        unsafe {
            ptr::write((base as *mut usize).add(1), new_size);
        }
        return user;
    }
    // These anonymous mappings are private to the producer until publication.
    // Grow the mapping without holding a second copy of the entire input.
    #[cfg(target_os = "linux")]
    if total & 1 != 0 {
        let slot_payload_cap = (total & !1).wrapping_sub(16);
        if new_size <= slot_payload_cap {
            unsafe {
                ptr::write((base as *mut usize).add(1), new_size);
                memset(user.add(old_size) as *mut c_void, 0, new_size - old_size);
            }
            return user;
        }
    } else if new_size <= isize::MAX as usize - 4096 - 16 {
        if new_size + 16 <= total {
            unsafe {
                ptr::write((base as *mut usize).add(1), new_size);
            }
            return user;
        }
        let next_total = align_up(new_size + 16, 4096);
        const MREMAP_MAYMOVE: i64 = 1;
        let addr = unsafe {
            linux::syscall6(
                linux::SYS_MREMAP,
                base as i64,
                total as i64,
                next_total as i64,
                MREMAP_MAYMOVE,
                0,
                0,
            )
        };
        if addr > 0 {
            let header = addr as *mut usize;
            unsafe {
                header.write(next_total);
                header.add(1).write(new_size);
                return header.add(2).cast();
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        let _ = total;
        if new_size > isize::MAX as usize - 16 {
            return ptr::null_mut();
        }
        let next_total = new_size + 16;
        let heap = process_heap();
        if heap == 0 {
            return ptr::null_mut();
        }
        let next_base = unsafe { windows::HeapReAlloc(heap, 0, base, next_total) };
        if next_base.is_null() {
            return ptr::null_mut();
        }
        let header = next_base as *mut usize;
        unsafe {
            header.write(next_total);
            header.add(1).write(new_size);
            return header.add(2).cast();
        }
    }
    #[cfg(target_os = "linux")]
    {
        let next = alloc(new_size);
        if next.is_null() {
            return ptr::null_mut();
        }
        let copy = if old_size < new_size {
            old_size
        } else {
            new_size
        };
        unsafe {
            memcpy(next as *mut c_void, user as *const c_void, copy);
        }
        free(user);
        next
    }
}

#[cfg(target_os = "linux")]
fn os_write(fd: i64, mut data: *const u8, mut len: usize) -> bool {
    while len != 0 {
        let written = unsafe { linux::syscall3(linux::SYS_WRITE, fd, data as i64, len as i64) };
        if written <= 0 {
            return false;
        }
        unsafe { data = data.add(written as usize) };
        len -= written as usize;
    }
    true
}

#[cfg(target_os = "windows")]
fn os_write(fd: i64, mut data: *const u8, mut len: usize) -> bool {
    let which = match fd {
        STDOUT_FD => windows::STD_OUTPUT_HANDLE,
        STDERR_FD => windows::STD_ERROR_HANDLE,
        _ => return false,
    };
    let handle = unsafe { windows::GetStdHandle(which) };
    if handle == 0 || handle == windows::INVALID_HANDLE_VALUE {
        return false;
    }
    while len != 0 {
        let chunk = if len > u32::MAX as usize {
            u32::MAX
        } else {
            len as u32
        };
        let mut written = 0u32;
        let ok = unsafe { windows::WriteFile(handle, data, chunk, &mut written, ptr::null_mut()) };
        if ok == 0 || written == 0 {
            return false;
        }
        unsafe { data = data.add(written as usize) };
        len -= written as usize;
    }
    true
}

fn write_bytes(fd: i64, bytes: &[u8]) -> bool {
    os_write(fd, bytes.as_ptr(), bytes.len())
}

fn write_str(fd: i64, text: &str) -> bool {
    write_bytes(fd, text.as_bytes())
}

fn write_i64(fd: i64, value: i64) {
    let mut buf = [0u8; 32];
    let len = format_i64(value, &mut buf);
    let _ = os_write(fd, buf.as_ptr(), len);
}

fn fatal_message(message: &str) -> ! {
    // Parallel jobs share no mutable runtime state. On concurrent faults
    // exactly one reports the error, flushes pending bytes and exits.
    use core::sync::atomic::{AtomicBool, Ordering};
    static EXITING: AtomicBool = AtomicBool::new(false);
    if EXITING.swap(true, Ordering::Relaxed) {
        loop {
            core::hint::spin_loop();
        }
    }
    let _ = try_flush_output();
    let _ = write_str(STDERR_FD, "sang runtime error: ");
    let _ = write_str(STDERR_FD, message);
    let _ = write_str(STDERR_FD, "\n");
    exit_process(1)
}

#[cfg(target_os = "linux")]
fn exit_process(code: i64) -> ! {
    unsafe {
        linux::syscall1(linux::SYS_EXIT_GROUP, code);
    }
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(target_os = "windows")]
fn exit_process(code: i64) -> ! {
    unsafe { windows::ExitProcess(code as u32) }
}

fn cstr_len(s: *const u8) -> usize {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, _mm_setzero_si128,
    };
    unsafe {
        let mut p = s;
        while (p as usize) & 15 != 0 {
            if *p == 0 {
                return p as usize - s as usize;
            }
            p = p.add(1);
        }
        let zero = _mm_setzero_si128();
        loop {
            let v = _mm_load_si128(p as *const __m128i);
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) as u32;
            if mask != 0 {
                return (p as usize - s as usize) + mask.trailing_zeros() as usize;
            }
            p = p.add(16);
        }
    }
}

unsafe fn cstr_bytes<'a>(s: *const u8) -> &'a [u8] {
    unsafe { core::slice::from_raw_parts(s, cstr_len(s)) }
}

fn format_i64(value: i64, buf: &mut [u8; 32]) -> usize {
    let mut pos = buf.len();
    let negative = value < 0;
    let mut magnitude = if negative {
        0u64.wrapping_sub(value as u64)
    } else {
        value as u64
    };
    loop {
        let digit = (magnitude % 10) as u8;
        pos -= 1;
        unsafe { ptr::write(buf.as_mut_ptr().add(pos), b'0' + digit) };
        magnitude /= 10;
        if magnitude == 0 {
            break;
        }
    }
    if negative {
        pos -= 1;
        unsafe { ptr::write(buf.as_mut_ptr().add(pos), b'-') };
    }
    let len = buf.len() - pos;
    unsafe {
        ptr::copy(buf.as_ptr().add(pos), buf.as_mut_ptr(), len);
    }
    len
}

fn parse_i64_bytes(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    unsafe fn byte_at(bytes: &[u8], index: usize) -> u8 {
        debug_assert!(index < bytes.len());
        unsafe { *bytes.as_ptr().add(index) }
    }
    let mut index = 0usize;
    let signed = matches!(unsafe { byte_at(bytes, 0) }, b'+' | b'-');
    let negative = if signed {
        index = 1;
        (unsafe { byte_at(bytes, 0) }) == b'-'
    } else {
        false
    };
    if index == bytes.len() {
        return None;
    }
    let limit = if negative {
        9_223_372_036_854_775_808u64
    } else {
        i64::MAX as u64
    };
    let mut value = 0u64;
    while index < bytes.len() {
        let byte = unsafe { byte_at(bytes, index) };
        if !byte.is_ascii_digit() {
            return None;
        }
        let digit = u64::from(byte - b'0');
        value = value.checked_mul(10)?.checked_add(digit)?;
        if value > limit {
            return None;
        }
        index += 1;
    }
    if negative {
        Some(0u64.wrapping_sub(value) as i64)
    } else {
        Some(value as i64)
    }
}

// Effect state, ARGC/ARGV and the I/O buffers stay thread-confined:
// mir::parallel::verify rejects effect and byte-I/O operations in every
// par_sum callback, so a CLONE_VM worker never reaches them via compiled code.
static mut EFFECT_HEAD: i64 = 0;
static mut ABORT_FRAME: i64 = 0;
static mut ABORT_VALUE: i64 = 0;
static mut ARGC: i64 = 0;
static mut ARGV: *const *const u8 = ptr::null();
static mut STRINGS: *mut *mut u8 = ptr::null_mut();
static mut STRING_COUNT: usize = 0;
static mut STRING_CAPACITY: usize = 0;

// CLONE_VM and CreateThread workers share this address space, so the string
// root table and released-page cache use the same spinlock discipline as the
// slab free lists. Lock order: STRING_LOCK before SLAB_LOCK, never reverse.
static STRING_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[inline]
fn string_lock() {
    use core::sync::atomic::Ordering;
    while STRING_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        while STRING_LOCK.load(Ordering::Relaxed) {
            core::hint::spin_loop();
        }
    }
}

#[inline]
fn string_unlock() {
    use core::sync::atomic::Ordering;
    STRING_LOCK.store(false, Ordering::Release);
}

unsafe fn frame_word(frame: i64, word: usize) -> *mut i64 {
    unsafe { (frame as *mut i64).add(word) }
}

fn simple_error(message: &str) -> ! {
    fatal_message(message)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_error(code: i64) {
    match code {
        1 => simple_error("division by zero"),
        2 => simple_error("integer division overflow"),
        4 => simple_error("unhandled effect"),
        _ => simple_error("maximum call depth exceeded"),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sangc_v2_rt_effect_push(frame: i64) {
    unsafe {
        ptr::write(frame_word(frame, 0), EFFECT_HEAD);
        EFFECT_HEAD = frame;
    }
}

#[no_mangle]
pub unsafe extern "C" fn sangc_v2_rt_effect_pop(frame: i64) {
    unsafe {
        EFFECT_HEAD = ptr::read(frame_word(frame, 0));
    }
}

#[no_mangle]
pub unsafe extern "C" fn sangc_v2_rt_effect_find(effect: i64) -> i64 {
    unsafe {
        let mut frame = EFFECT_HEAD;
        while frame != 0 {
            if ptr::read(frame_word(frame, 1)) == effect {
                return frame;
            }
            frame = ptr::read(frame_word(frame, 0));
        }
        0
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_effect_pending() -> i64 {
    unsafe { ABORT_FRAME }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_effect_abort(frame: i64, value: i64) {
    unsafe {
        ABORT_FRAME = frame;
        ABORT_VALUE = value;
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_effect_take() -> i64 {
    unsafe {
        let value = ABORT_VALUE;
        ABORT_FRAME = 0;
        ABORT_VALUE = 0;
        value
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_args_len() -> i64 {
    unsafe { ARGC }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_arg_at(index: i64) -> i64 {
    unsafe {
        if index < 0 || index >= ARGC {
            simple_error("arg_at index out of bounds");
        }
        *ARGV.offset(index as isize) as i64
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_count_byte(s: *const u8, byte: i64) -> i64 {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, _mm_set1_epi8,
        _mm_setzero_si128,
    };
    let target = byte as u8;
    if target == 0 {
        return 0;
    }
    let mut count = 0i64;
    unsafe {
        let mut p = s;
        while (p as usize) & 15 != 0 {
            let b = *p;
            if b == 0 {
                return count;
            }
            if b == target {
                count += 1;
            }
            p = p.add(1);
        }
        let zero = _mm_setzero_si128();
        let needle = _mm_set1_epi8(target as i8);
        loop {
            let v = _mm_load_si128(p as *const __m128i);
            let nul_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) as u32;
            let eq_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, needle)) as u32;
            if nul_mask != 0 {
                let first_nul = nul_mask.trailing_zeros();
                let valid_mask = (1u32 << first_nul) - 1;
                count += (eq_mask & valid_mask).count_ones() as i64;
                return count;
            }
            count += eq_mask.count_ones() as i64;
            p = p.add(16);
        }
    }
}

fn keep_string(data: *mut u8) -> *mut u8 {
    string_lock();
    unsafe {
        if STRING_COUNT == STRING_CAPACITY {
            let old_capacity = STRING_CAPACITY;
            let capacity = if old_capacity == 0 {
                16
            } else {
                old_capacity.checked_mul(2).unwrap_or_else(|| {
                    simple_error("string allocation failed");
                })
            };
            let byte_size = capacity
                .checked_mul(core::mem::size_of::<*mut u8>())
                .unwrap_or_else(|| {
                    simple_error("string allocation failed");
                });
            let next = alloc(byte_size);
            if next.is_null() {
                simple_error("string allocation failed");
            }
            if !STRINGS.is_null() {
                memcpy(
                    next as *mut c_void,
                    STRINGS as *const c_void,
                    STRING_COUNT * core::mem::size_of::<*mut u8>(),
                );
                free(STRINGS as *mut u8);
            }
            STRINGS = next as *mut *mut u8;
            STRING_CAPACITY = capacity;
        }
        ptr::write(STRINGS.add(STRING_COUNT), data);
        STRING_COUNT += 1;
    }
    string_unlock();
    data
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_mark() -> i64 {
    string_lock();
    let count = unsafe { STRING_COUNT } as i64;
    string_unlock();
    count
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_keep(mut mark: i64, value: i64, words: i64) -> i64 {
    string_lock();
    unsafe {
        let mut root_index = 0i64;
        while root_index < if words != 0 { words } else { 1 } {
            let root = if words != 0 {
                ptr::read((value as *const i64).offset(root_index as isize))
            } else {
                value
            };
            let mut i = mark as usize;
            while i < STRING_COUNT {
                if ptr::read(STRINGS.add(i)) as i64 == root {
                    let saved = ptr::read(STRINGS.add(i));
                    ptr::write(STRINGS.add(i), ptr::read(STRINGS.add(mark as usize)));
                    ptr::write(STRINGS.add(mark as usize), saved);
                    mark += 1;
                    break;
                }
                i += 1;
            }
            root_index += 1;
        }
    }
    string_unlock();
    mark
}

// Caller must hold STRING_LOCK.
unsafe fn str_reset_locked(mark: i64) -> i64 {
    unsafe {
        while STRING_COUNT > mark as usize {
            STRING_COUNT -= 1;
            release_string_locked(ptr::read(STRINGS.add(STRING_COUNT)));
        }
        0
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_reset(mark: i64) -> i64 {
    string_lock();
    let result = unsafe { str_reset_locked(mark) };
    string_unlock();
    result
}

// A line-oriented program often discards several short strings at each
// iteration. Reuse at most 64 KiB of released pages on the calling thread.
// Kept roots never enter this cache. Each producer writes every visible byte
// and its own NUL terminator before exposing storage to Sang.
const SMALL_STRING_BYTES: usize = 4096 - 16;
const CACHED_PAGES: usize = 16;
static mut RELEASED: [*mut u8; CACHED_PAGES] = [ptr::null_mut(); CACHED_PAGES];
static mut RELEASED_COUNT: usize = 0;

// Caller must hold STRING_LOCK.
unsafe fn release_string_locked(data: *mut u8) {
    unsafe {
        if RELEASED_COUNT < CACHED_PAGES && allocation_base(data).2 == SMALL_STRING_BYTES {
            RELEASED[RELEASED_COUNT] = data;
            RELEASED_COUNT += 1;
        } else {
            free(data);
        }
    }
}

fn release_string(data: *mut u8) {
    string_lock();
    unsafe { release_string_locked(data) };
    string_unlock();
}

// Caller must hold STRING_LOCK. Every caller writes all len bytes plus the NUL
// terminator before the string is exposed, so the payload need not be zeroed.
unsafe fn string_alloc_locked(len: usize) -> *mut u8 {
    if len == usize::MAX || len >= i64::MAX as usize {
        simple_error("string too long");
    }
    let data = if len >= SMALL_STRING_BYTES {
        alloc_unzeroed(len + 1)
    } else {
        unsafe {
            if RELEASED_COUNT == 0 {
                alloc_unzeroed(SMALL_STRING_BYTES)
            } else {
                RELEASED_COUNT -= 1;
                // Only release_string_locked grows the count, up to CACHED_PAGES.
                ptr::addr_of!(RELEASED)
                    .cast::<*mut u8>()
                    .add(RELEASED_COUNT)
                    .read()
            }
        }
    };
    if data.is_null() {
        simple_error("string allocation failed");
    }
    unsafe { ptr::write(data.add(len), 0) };
    data
}

fn string_alloc(len: usize) -> *mut u8 {
    string_lock();
    let data = unsafe { string_alloc_locked(len) };
    string_unlock();
    data
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_len(s: *const u8) -> i64 {
    cstr_len(s) as i64
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_gpu_levenshtein_sum(_s: *const u8, _iters: i64) -> i64 {
    simple_error("gpu_levenshtein_sum is only supported under `sangc v2 run` (JIT host CUDA)")
}

// Feature probe for AVX2/BMI2 kernel dispatch; CPUID itself never faults,
// so pre-AVX2 CPUs simply get 0.
#[no_mangle]
pub extern "C" fn sangc_v2_rt_cpu_has_avx2_bmi2() -> i64 {
    i64::from(cpu::has_avx2_bmi2())
}

/// `inflate_raw(src, dst)` builtin: decodes a raw DEFLATE stream into the
/// owned `dst` bytes buffer, returning the decoded length or a negative
/// error code. Dispatches to the AVX2/BMI2 kernel only after a cached
/// CPUID probe, so older x86-64 CPUs run the scalar kernel without SIGILL.
#[no_mangle]
pub extern "C" fn sangc_v2_rt_inflate_raw(src: i64, dst: i64) -> i64 {
    buffer::inflate_raw(src, dst)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_byte_at(s: *const u8, idx: i64) -> i64 {
    if idx < 0 {
        simple_error("str_byte_at index out of bounds");
    }
    let target = idx as usize;
    if contains_nul(s, target + 1) {
        simple_error("str_byte_at index out of bounds");
    }
    unsafe { i64::from(*s.add(target)) }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_int_to_str(n: i64) -> *mut u8 {
    let mut buf = [0u8; 32];
    let len = format_i64(n, &mut buf);
    let data = string_alloc(len);
    unsafe {
        memcpy(data as *mut c_void, buf.as_ptr() as *const c_void, len);
    }
    keep_string(data)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_eq(a: *const u8, b: *const u8) -> i64 {
    if a == b {
        return 1;
    }
    i64::from(unsafe { strcmp(a, b) } == 0)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_concat(a: *const u8, b: *const u8) -> *mut u8 {
    let left = cstr_len(a);
    let right = cstr_len(b);
    if right > usize::MAX - left {
        simple_error("string too long");
    }
    let data = string_alloc(left + right);
    unsafe {
        memcpy(data as *mut c_void, a as *const c_void, left);
        memcpy(data.add(left) as *mut c_void, b as *const c_void, right);
    }
    keep_string(data)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_str_slice(s: *const u8, start: i64, end: i64) -> *mut u8 {
    if start < 0 || end < start || end as usize > cstr_len(s) {
        simple_error("str_slice bounds out of range");
    }
    let len = (end - start) as usize;
    let data = string_alloc(len);
    unsafe {
        memcpy(
            data as *mut c_void,
            s.add(start as usize) as *const c_void,
            len,
        );
    }
    keep_string(data)
}

const ERR_INVALID_INTEGER: &[u8] = b"invalid integer\0";
const ERR_READ_FILE: &[u8] = b"read_file failed\0";
const ERR_WRITE_FILE: &[u8] = b"write_file failed\0";
const ERR_FILE_CONTAINS_NUL: &[u8] = b"file contains NUL\0";

unsafe fn write_result(out: *mut i64, result: Result<i64, &'static [u8]>) {
    let (tag, value) = match result {
        Ok(value) => (0, value),
        Err(message) => (1, message.as_ptr() as i64),
    };
    unsafe {
        ptr::write(out, tag);
        ptr::write(out.add(1), value);
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_parse_int(s: *const u8, out: *mut i64) {
    let result = parse_i64_bytes(unsafe { cstr_bytes(s) }).ok_or(ERR_INVALID_INTEGER);
    unsafe { write_result(out, result) };
}

#[cfg(target_os = "linux")]
fn os_open_read(path: *const u8) -> i64 {
    unsafe { linux::syscall3(linux::SYS_OPENAT, -100, path as i64, 0) }
}

#[cfg(target_os = "linux")]
fn os_open_write(path: *const u8) -> i64 {
    unsafe {
        linux::syscall6(
            linux::SYS_OPENAT,
            -100,
            path as i64,
            1 | 64 | 512,
            0o666,
            0,
            0,
        )
    }
}

#[cfg(target_os = "linux")]
fn os_valid_fd(fd: i64) -> bool {
    fd >= 0
}

#[cfg(target_os = "linux")]
fn os_close(fd: i64) -> bool {
    unsafe { linux::syscall1(linux::SYS_CLOSE, fd) == 0 }
}

#[cfg(target_os = "linux")]
fn os_read(fd: i64, data: *mut u8, len: usize) -> i64 {
    unsafe { linux::syscall3(linux::SYS_READ, fd, data as i64, len as i64) }
}

#[cfg(target_os = "windows")]
fn utf8_to_wide(path: *const u8) -> *mut u16 {
    let len = cstr_len(path);
    if len > i32::MAX as usize {
        return ptr::null_mut();
    }
    if len == 0 {
        let data = alloc(2) as *mut u16;
        if !data.is_null() {
            unsafe { ptr::write(data, 0) };
        }
        return data;
    }
    let needed = unsafe {
        windows::MultiByteToWideChar(
            windows::CP_UTF8,
            windows::MB_ERR_INVALID_CHARS,
            path,
            len as i32,
            ptr::null_mut(),
            0,
        )
    };
    if needed <= 0 {
        return ptr::null_mut();
    }
    let bytes = (needed as usize + 1) * core::mem::size_of::<u16>();
    let data = alloc(bytes) as *mut u16;
    if data.is_null() {
        return ptr::null_mut();
    }
    let written = unsafe {
        windows::MultiByteToWideChar(
            windows::CP_UTF8,
            windows::MB_ERR_INVALID_CHARS,
            path,
            len as i32,
            data,
            needed,
        )
    };
    if written != needed {
        free(data as *mut u8);
        return ptr::null_mut();
    }
    unsafe { ptr::write(data.add(needed as usize), 0) };
    data
}

#[cfg(target_os = "windows")]
fn len_wide(mut text: *const u16) -> usize {
    let mut len = 0usize;
    unsafe {
        while ptr::read_volatile(text) != 0 {
            len += 1;
            text = text.add(1);
        }
    }
    len
}

#[cfg(target_os = "windows")]
fn with_wide_path<T>(path: *const u8, f: impl FnOnce(*const u16) -> T) -> Option<T> {
    let len = cstr_len(path);
    if len > i32::MAX as usize {
        return None;
    }
    if len == 0 {
        let empty = [0u16; 1];
        return Some(f(empty.as_ptr()));
    }
    let mut stack_buf = [0u16; 512];
    if len < stack_buf.len() {
        let written = unsafe {
            windows::MultiByteToWideChar(
                windows::CP_UTF8,
                windows::MB_ERR_INVALID_CHARS,
                path,
                len as i32,
                stack_buf.as_mut_ptr(),
                (stack_buf.len() - 1) as i32,
            )
        };
        if written <= 0 || written as usize >= stack_buf.len() {
            return None;
        }
        unsafe {
            *stack_buf.as_mut_ptr().add(written as usize) = 0;
        }
        return Some(f(stack_buf.as_ptr()));
    }
    let wide = utf8_to_wide(path);
    if wide.is_null() {
        return None;
    }
    let result = f(wide);
    free(wide as *mut u8);
    Some(result)
}

#[cfg(target_os = "windows")]
fn os_open_read(path: *const u8) -> i64 {
    with_wide_path(path, |wide| unsafe {
        windows::CreateFileW(
            wide,
            windows::GENERIC_READ,
            windows::FILE_SHARE_READ | windows::FILE_SHARE_WRITE,
            ptr::null_mut(),
            windows::OPEN_EXISTING,
            windows::FILE_ATTRIBUTE_NORMAL,
            0,
        ) as i64
    })
    .unwrap_or(windows::INVALID_HANDLE_VALUE as i64)
}

#[cfg(target_os = "windows")]
fn os_open_write(path: *const u8) -> i64 {
    with_wide_path(path, |wide| unsafe {
        windows::CreateFileW(
            wide,
            windows::GENERIC_WRITE,
            0,
            ptr::null_mut(),
            windows::CREATE_ALWAYS,
            windows::FILE_ATTRIBUTE_NORMAL,
            0,
        ) as i64
    })
    .unwrap_or(windows::INVALID_HANDLE_VALUE as i64)
}

#[cfg(target_os = "windows")]
fn os_valid_fd(fd: i64) -> bool {
    fd != windows::INVALID_HANDLE_VALUE as i64 && fd != 0
}

#[cfg(target_os = "windows")]
fn os_close(fd: i64) -> bool {
    unsafe { windows::CloseHandle(fd as isize) != 0 }
}

#[cfg(target_os = "windows")]
fn os_read(fd: i64, data: *mut u8, len: usize) -> i64 {
    let chunk = if len > u32::MAX as usize {
        u32::MAX
    } else {
        len as u32
    };
    let mut read = 0u32;
    let ok = unsafe { windows::ReadFile(fd as isize, data, chunk, &mut read, ptr::null_mut()) };
    if ok == 0 {
        -1
    } else {
        read as i64
    }
}

fn contains_nul(data: *const u8, len: usize) -> bool {
    use core::arch::x86_64::{
        __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_setzero_si128,
    };
    unsafe {
        let mut i = 0usize;
        let zero = _mm_setzero_si128();
        while i + 16 <= len {
            let v = _mm_loadu_si128(data.add(i) as *const __m128i);
            if _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) != 0 {
                return true;
            }
            i += 16;
        }
        while i < len {
            if *data.add(i) == 0 {
                return true;
            }
            i += 1;
        }
    }
    false
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_read_file(path: *const u8, out: *mut i64) {
    let mut result = Err(ERR_READ_FILE);
    let fd = os_open_read(path);
    let valid = os_valid_fd(fd);
    if valid {
        let mut capacity = 4096usize;
        #[cfg(target_os = "windows")]
        {
            let mut file_size = 0i64;
            if unsafe { windows::GetFileSizeEx(fd as isize, &mut file_size) } != 0 && file_size > 0
            {
                let size = file_size as usize;
                if size >= i64::MAX as usize - 1 {
                    os_close(fd);
                    simple_error("string too long");
                }
                capacity = size + 1;
            }
        }
        let mut len = 0usize;
        let mut data = alloc(capacity + 1);
        if data.is_null() {
            simple_error("string allocation failed");
        }
        let mut io_error = false;
        loop {
            if len == capacity {
                let next_capacity = match capacity.checked_mul(2) {
                    Some(value) if value < i64::MAX as usize => value,
                    _ => {
                        free(data);
                        os_close(fd);
                        simple_error("string too long");
                    }
                };
                let next = realloc(data, next_capacity + 1);
                if next.is_null() {
                    free(data);
                    os_close(fd);
                    simple_error("string allocation failed");
                }
                data = next;
                capacity = next_capacity;
            }
            let n = os_read(fd, unsafe { data.add(len) }, capacity - len);
            if n < 0 {
                io_error = true;
                break;
            }
            if n == 0 {
                break;
            }
            len += n as usize;
        }
        let closed = os_close(fd);
        if !io_error && closed {
            if contains_nul(data, len) {
                free(data);
                result = Err(ERR_FILE_CONTAINS_NUL);
            } else {
                unsafe { ptr::write(data.add(len), 0) };
                result = Ok(keep_string(data) as i64);
            }
        } else {
            free(data);
        }
    }
    unsafe { write_result(out, result) };
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_write_file(path: *const u8, content: *const u8, out: *mut i64) {
    let mut result = Err(ERR_WRITE_FILE);
    let fd = os_open_write(path);
    let valid = os_valid_fd(fd);
    if valid {
        let len = cstr_len(content);
        let ok = os_write_file(fd, content, len);
        if ok && os_close(fd) {
            result = Ok(len as i64);
        } else {
            os_close(fd);
        }
    }
    unsafe { write_result(out, result) };
}

#[cfg(target_os = "linux")]
fn os_write_file(fd: i64, data: *const u8, len: usize) -> bool {
    os_write(fd, data, len)
}

#[cfg(target_os = "windows")]
fn os_write_file(fd: i64, mut data: *const u8, mut len: usize) -> bool {
    while len != 0 {
        let chunk = if len > u32::MAX as usize {
            u32::MAX
        } else {
            len as u32
        };
        let mut written = 0u32;
        let ok =
            unsafe { windows::WriteFile(fd as isize, data, chunk, &mut written, ptr::null_mut()) };
        if ok == 0 || written == 0 {
            return false;
        }
        unsafe { data = data.add(written as usize) };
        len -= written as usize;
    }
    true
}

#[cfg(target_os = "linux")]
fn os_read_stdin(data: *mut u8) -> i64 {
    loop {
        let n = os_read(STDIN_FD, data, IO_CAPACITY);
        if n != -4 {
            // EINTR
            return n;
        }
    }
}

#[cfg(target_os = "windows")]
fn os_read_stdin(data: *mut u8) -> i64 {
    let handle = unsafe { windows::GetStdHandle(windows::STD_INPUT_HANDLE) };
    if handle == 0 || handle == windows::INVALID_HANDLE_VALUE {
        return -1;
    }
    let mut read = 0u32;
    let ok =
        unsafe { windows::ReadFile(handle, data, IO_CAPACITY as u32, &mut read, ptr::null_mut()) };
    if ok != 0 {
        read as i64
    } else if unsafe { windows::GetLastError() } == windows::ERROR_BROKEN_PIPE {
        0
    } else {
        -1
    }
}

// Only the calling thread can perform I/O. During a parallel reduction it
// cannot touch the buffers, except through the one winning fatal_message.
// Drain output on line boundaries, before blocking for input, before other
// output and on exit.
const IO_CAPACITY: usize = 65536;
static mut INPUT: [u8; IO_CAPACITY] = [0; IO_CAPACITY];
static mut INPUT_POS: usize = 0;
static mut INPUT_END: usize = 0;
static mut OUTPUT: [u8; IO_CAPACITY] = [0; IO_CAPACITY];
static mut OUTPUT_LEN: usize = 0;

fn flush_output() {
    if !try_flush_output() {
        simple_error("stdout write failed");
    }
}

fn try_flush_output() -> bool {
    unsafe {
        let len = OUTPUT_LEN;
        // Clear before reporting errors so the diagnostic cannot retry a partial write.
        OUTPUT_LEN = 0;
        len == 0 || os_write(STDOUT_FD, ptr::addr_of!(OUTPUT).cast(), len)
    }
}

fn input_ready() -> Result<bool, &'static [u8]> {
    unsafe {
        if INPUT_POS == INPUT_END {
            flush_output();
            let n = os_read_stdin(ptr::addr_of_mut!(INPUT).cast());
            if n < 0 {
                return Err(b"stdin read failed\0");
            }
            INPUT_POS = 0;
            INPUT_END = n as usize;
        }
        Ok(INPUT_POS < INPUT_END)
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_read_byte() -> i64 {
    if !input_ready().unwrap_or_else(|_| simple_error("stdin read failed")) {
        return -1;
    }
    // The OS returns at most IO_CAPACITY bytes per successful refill.
    unsafe {
        let byte = ptr::addr_of!(INPUT).cast::<u8>().add(INPUT_POS).read();
        INPUT_POS += 1;
        i64::from(byte)
    }
}

// Keep LF when present, so an empty string means EOF. If a NUL makes a
// line unrepresentable, consume through its delimiter before returning Err.
fn read_line() -> Result<i64, &'static [u8]> {
    let mut capacity = SMALL_STRING_BYTES - 1;
    let mut line = string_alloc(capacity);
    let mut len = 0;
    let mut nul = false;
    loop {
        match input_ready() {
            Ok(false) => break,
            Err(e) => {
                release_string(line);
                return Err(e);
            }
            Ok(true) => {}
        }
        // Only this thread consumes input. Scan the current refill once,
        // leaving bytes following the first LF for the next byte or line.
        unsafe {
            use core::arch::x86_64::{
                __m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
                _mm_setzero_si128,
            };
            let input = ptr::addr_of!(INPUT).cast::<u8>();
            let start = INPUT_POS;
            let zero = _mm_setzero_si128();
            let lf = _mm_set1_epi8(b'\n' as i8);
            let mut found_lf = false;
            while INPUT_POS + 16 <= INPUT_END {
                let v = _mm_loadu_si128(input.add(INPUT_POS) as *const __m128i);
                let nul_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, zero)) as u32;
                let lf_mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, lf)) as u32;
                if lf_mask != 0 {
                    let first_lf = lf_mask.trailing_zeros();
                    let before_lf = (1u32 << first_lf) - 1;
                    if (nul_mask & before_lf) != 0 {
                        nul = true;
                    }
                    INPUT_POS += first_lf as usize + 1;
                    found_lf = true;
                    break;
                }
                if nul_mask != 0 {
                    nul = true;
                }
                INPUT_POS += 16;
            }
            if !found_lf {
                while INPUT_POS < INPUT_END {
                    let byte = input.add(INPUT_POS).read();
                    INPUT_POS += 1;
                    nul |= byte == 0;
                    if byte == b'\n' {
                        break;
                    }
                }
            }
            if !nul {
                let chunk = INPUT_POS - start;
                if len + chunk > capacity {
                    capacity = (capacity * 2).max(len + chunk);
                    if capacity >= i64::MAX as usize {
                        simple_error("string too long");
                    }
                    line = realloc(line, capacity + 1);
                    if line.is_null() {
                        simple_error("string allocation failed");
                    }
                }
                ptr::copy_nonoverlapping(input.add(start), line.add(len), chunk);
                len += chunk;
            }
            // input_ready() guaranteed at least one byte in this refill.
            if input.add(INPUT_POS - 1).read() == b'\n' {
                break;
            }
        }
    }
    if nul {
        release_string(line);
        return Err(b"line contains NUL\0");
    }
    unsafe { line.add(len).write(0) };
    Ok(keep_string(line) as i64)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_read_line(out: *mut i64) {
    unsafe { write_result(out, read_line()) };
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_write_byte(value: i64) -> i64 {
    let byte = value as u8;
    unsafe {
        // A full buffer is drained before returning to the caller.
        ptr::write(ptr::addr_of_mut!(OUTPUT).cast::<u8>().add(OUTPUT_LEN), byte);
        OUTPUT_LEN += 1;
        if OUTPUT_LEN == IO_CAPACITY || byte == b'\n' {
            flush_output();
        }
    }
    i64::from(byte)
}

fn write_output_bytes(data: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    unsafe {
        if OUTPUT_LEN + len <= IO_CAPACITY {
            ptr::copy_nonoverlapping(
                data,
                ptr::addr_of_mut!(OUTPUT).cast::<u8>().add(OUTPUT_LEN),
                len,
            );
            OUTPUT_LEN += len;
        } else {
            flush_output();
            if len < IO_CAPACITY {
                ptr::copy_nonoverlapping(data, ptr::addr_of_mut!(OUTPUT).cast::<u8>(), len);
                OUTPUT_LEN = len;
            } else if !os_write(STDOUT_FD, data, len) {
                simple_error("stdout write failed");
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_print(s: *const u8) -> i64 {
    let len = cstr_len(s);
    write_output_bytes(s, len);
    0
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_println(s: *const u8) -> i64 {
    let len = cstr_len(s);
    write_output_bytes(s, len);
    write_output_bytes(b"\n".as_ptr(), 1);
    flush_output();
    0
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_eprintln(s: *const u8) -> i64 {
    flush_output();
    let len = cstr_len(s);
    if !os_write(STDERR_FD, s, len) || !write_str(STDERR_FD, "\n") {
        simple_error("stderr write failed");
    }
    0
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_exit(code: i64) -> i64 {
    flush_output();
    if !(0..=255).contains(&code) {
        simple_error("exit code out of range");
    }
    exit_process(code)
}

fn missing_integer_argument(index: i64) -> ! {
    flush_output();
    let _ = write_str(STDERR_FD, "sang runtime error: missing integer argument ");
    write_i64(STDERR_FD, index);
    let _ = write_str(STDERR_FD, "\n");
    exit_process(1)
}

fn invalid_integer_argument(index: i64) -> ! {
    flush_output();
    let _ = write_str(STDERR_FD, "sang runtime error: invalid integer argument ");
    write_i64(STDERR_FD, index);
    let _ = write_str(STDERR_FD, "\n");
    exit_process(1)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_arg(index: i64) -> i64 {
    unsafe {
        if index < 0 {
            simple_error("invalid argument index");
        }
        if index >= ARGC - 1 {
            missing_integer_argument(index);
        }
        let text = *ARGV.offset((index + 1) as isize);
        parse_i64_bytes(cstr_bytes(text)).unwrap_or_else(|| invalid_integer_argument(index))
    }
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn sangc_linux_entry(argc: i64, argv: *const *const u8) -> ! {
    unsafe {
        run_program(argc, argv);
    }
}

#[cfg(target_os = "windows")]
fn wide_to_utf8(text: *const u16, len: usize) -> *mut u8 {
    if len > i32::MAX as usize {
        return ptr::null_mut();
    }
    if len == 0 {
        let data = alloc(1);
        if !data.is_null() {
            unsafe { ptr::write(data, 0) };
        }
        return data;
    }
    let needed = unsafe {
        windows::WideCharToMultiByte(
            windows::CP_UTF8,
            windows::WC_ERR_INVALID_CHARS,
            text,
            len as i32,
            ptr::null_mut(),
            0,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    if needed <= 0 {
        return ptr::null_mut();
    }
    let data = alloc(needed as usize + 1);
    if data.is_null() {
        return ptr::null_mut();
    }
    let written = unsafe {
        windows::WideCharToMultiByte(
            windows::CP_UTF8,
            windows::WC_ERR_INVALID_CHARS,
            text,
            len as i32,
            data,
            needed,
            ptr::null(),
            ptr::null_mut(),
        )
    };
    if written != needed {
        free(data);
        return ptr::null_mut();
    }
    unsafe { ptr::write(data.add(needed as usize), 0) };
    data
}

#[cfg(target_os = "windows")]
fn parse_command_line() -> (i64, *const *const u8) {
    let source = unsafe { windows::GetCommandLineW() };
    if source.is_null() {
        simple_error("command line unavailable");
    }
    let len = len_wide(source);
    let text = alloc((len + 1) * core::mem::size_of::<u16>()) as *mut u16;
    if text.is_null() {
        simple_error("string allocation failed");
    }
    unsafe {
        memcpy(
            text as *mut c_void,
            source as *const c_void,
            len * core::mem::size_of::<u16>(),
        );
        ptr::write(text.add(len), 0);
    }
    let max_args = len / 2 + 2;
    let wide_argv = alloc(max_args * core::mem::size_of::<*const u16>()) as *mut *const u16;
    if wide_argv.is_null() {
        simple_error("string allocation failed");
    }
    let backslash = b'\\' as u16;
    let quote = b'\"' as u16;
    let mut argc = 0usize;
    let mut pos = 0usize;
    let mut end = 0usize;
    while pos < len {
        while pos < len
            && matches!(unsafe { ptr::read(text.add(pos)) }, x if x == b' ' as u16 || x == b'\t' as u16)
        {
            pos += 1;
        }
        if pos >= len {
            break;
        }
        let start = end;
        let mut quoted = false;
        while pos < len {
            let mut slashes = 0usize;
            while pos < len && unsafe { ptr::read(text.add(pos)) } == backslash {
                slashes += 1;
                pos += 1;
            }
            let at_end = pos >= len;
            let unit = if at_end {
                0
            } else {
                unsafe { ptr::read(text.add(pos)) }
            };
            if at_end || (!quoted && (unit == b' ' as u16 || unit == b'\t' as u16)) {
                for _ in 0..slashes {
                    unsafe { ptr::write(text.add(end), backslash) };
                    end += 1;
                }
                if !at_end {
                    pos += 1;
                }
                break;
            }
            if unit == quote {
                if slashes % 2 == 0 {
                    for _ in 0..slashes / 2 {
                        unsafe { ptr::write(text.add(end), backslash) };
                        end += 1;
                    }
                    quoted = !quoted;
                } else {
                    for _ in 0..(slashes - 1) / 2 {
                        unsafe { ptr::write(text.add(end), backslash) };
                        end += 1;
                    }
                    unsafe { ptr::write(text.add(end), quote) };
                    end += 1;
                }
                pos += 1;
                continue;
            }
            for _ in 0..slashes {
                unsafe { ptr::write(text.add(end), backslash) };
                end += 1;
            }
            unsafe { ptr::write(text.add(end), unit) };
            end += 1;
            pos += 1;
        }
        unsafe {
            ptr::write(text.add(end), 0);
            end += 1;
            ptr::write(wide_argv.add(argc), text.add(start));
        }
        argc += 1;
    }

    let argv = alloc((argc + 1) * core::mem::size_of::<*const u8>()) as *mut *const u8;
    if argv.is_null() {
        simple_error("string allocation failed");
    }
    for index in 0..argc {
        let wide = unsafe { ptr::read(wide_argv.add(index)) };
        let utf8 = wide_to_utf8(wide, len_wide(wide));
        if utf8.is_null() {
            simple_error("command line encoding unsupported");
        }
        unsafe { ptr::write(argv.add(index), utf8) };
    }
    unsafe { ptr::write(argv.add(argc), ptr::null::<u8>()) };
    free(text as *mut u8);
    free(wide_argv as *mut u8);
    (argc as i64, argv as *const *const u8)
}

#[cfg(target_os = "windows")]
#[no_mangle]
pub extern "C" fn sangc_v2_start() -> ! {
    let (argc, argv) = parse_command_line();
    unsafe { run_program(argc, argv) }
}

unsafe fn run_program(argc: i64, argv: *const *const u8) -> ! {
    unsafe {
        ARGC = argc;
        ARGV = argv;
        let result = sang_v2_main(CALL_STACK_BUDGET_BYTES);
        flush_output();
        sangc_v2_rt_str_reset(0);
        string_lock();
        let strings = STRINGS;
        STRINGS = ptr::null_mut();
        STRING_CAPACITY = 0;
        string_unlock();
        if !strings.is_null() {
            free(strings as *mut u8);
        }
        #[cfg(sang_print_result)]
        {
            let mut buf = [0u8; 32];
            let len = format_i64(result, &mut buf);
            if !os_write(STDOUT_FD, buf.as_ptr(), len) || !write_str(STDOUT_FD, "\n") {
                simple_error("stdout write failed");
            }
        }
        #[cfg(not(sang_print_result))]
        {
            let _ = result;
        }
        exit_process(0);
    }
}
