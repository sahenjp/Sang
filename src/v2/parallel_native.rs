//! Synchronous native workers for standalone programs. Each task owns its
//! storage until the OS confirms the thread has fully exited. On allocation
//! or spawn failure its partition runs on the requesting thread.
use super::parallel::{Job, Reduce, MAX_WORKERS, STACK_SIZE};
use super::{fatal_message, sangc_v2_rt_buffer_len};
#[cfg(target_os = "linux")]
use super::{os_alloc, os_free};
use core::sync::atomic::{AtomicI64, Ordering};

struct Task {
    job: Job,
    result: AtomicI64,
    #[cfg(target_os = "linux")]
    tid: core::sync::atomic::AtomicI32,
}

struct Worker {
    task: *mut Task,
    #[cfg(target_os = "windows")]
    handle: super::windows::Handle,
}

// Called on a new OS stack. Only the immutable job and atomic result are
// touched here. Both platforms keep the task alive until after thread exit.
#[no_mangle]
unsafe extern "system" fn sangc_v2_rt_worker(raw: *mut u8) -> u32 {
    let task = unsafe { &*raw.cast::<Task>() };
    task.result.store(task.job.run(), Ordering::Release);
    0
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use crate::linux::{syscall3, syscall6};

    // clone returns in two threads with different stacks. Only the parent
    // can return through the original Rust frame. Linux preserves r9 across
    // syscall, so the child sees the task pointer and a 16-byte aligned rsp.
    core::arch::global_asm!(
        ".text",
        ".globl sangc_v2_rt_clone",
        ".type sangc_v2_rt_clone,@function",
        "sangc_v2_rt_clone:",
        "mov r9, rcx",
        "mov r10, rdx",
        "xor r8d, r8d",
        "mov eax, 56",
        "syscall",
        "test rax, rax",
        "jnz 2f",
        "xor ebp, ebp",
        "mov rdi, r9",
        "call sangc_v2_rt_worker",
        "xor edi, edi",
        "mov eax, 60",
        "syscall",
        "ud2",
        "2: ret",
        ".size sangc_v2_rt_clone, . - sangc_v2_rt_clone",
    );
    extern "C" {
        fn sangc_v2_rt_clone(flags: usize, top: *mut u8, tid: *mut i32, task: *mut u8) -> i64;
    }

    // x86-64 Linux base page. The low page holds the task, then one guard
    // page, then the worker stack growing down from the end of the mapping.
    const PAGE: usize = 4096;
    const MAPPING: usize = PAGE * 2 + STACK_SIZE;
    const _: () = assert!(core::mem::size_of::<Task>() <= PAGE);
    const SYS_MPROTECT: i64 = 10;
    const SYS_FUTEX: i64 = 202;
    const FUTEX_WAIT: i64 = 0;
    const CLONE_VM: usize = 0x100;
    const CLONE_FS: usize = 0x200;
    const CLONE_FILES: usize = 0x400;
    const CLONE_SIGHAND: usize = 0x800;
    const CLONE_THREAD: usize = 0x10000;
    const CLONE_PARENT_SETTID: usize = 0x100000;
    const CLONE_CHILD_CLEARTID: usize = 0x200000;

    impl Worker {
        pub(super) fn spawn(job: Job) -> Option<Self> {
            let base = os_alloc(MAPPING);
            if base.is_null() {
                return None;
            }
            // SAFETY: base is a fresh zeroed mapping owned by this worker.
            // The kernel writes its tid before returning to the parent and
            // clears it with a shared futex wake at thread termination.
            unsafe {
                if syscall3(SYS_MPROTECT, base.add(PAGE) as i64, PAGE as i64, 0) != 0 {
                    os_free(base, MAPPING);
                    return None;
                }
                let task = base.cast::<Task>();
                task.write(Task {
                    job,
                    result: AtomicI64::new(0),
                    tid: 0.into(),
                });
                let flags = CLONE_VM
                    | CLONE_FS
                    | CLONE_FILES
                    | CLONE_SIGHAND
                    | CLONE_THREAD
                    | CLONE_PARENT_SETTID
                    | CLONE_CHILD_CLEARTID;
                if sangc_v2_rt_clone(flags, base.add(MAPPING), (*task).tid.as_ptr(), base) < 0 {
                    os_free(base, MAPPING);
                    return None;
                }
                Some(Self { task })
            }
        }

        pub(super) fn join(self) -> i64 {
            // SAFETY: this is the sole owner of the mapping. Spurious wakes,
            // EINTR and an exit between load and wait all recheck the tid.
            unsafe {
                let tid = &(*self.task).tid;
                loop {
                    let current = tid.load(Ordering::Acquire);
                    if current == 0 {
                        break;
                    }
                    syscall6(
                        SYS_FUTEX,
                        tid.as_ptr() as i64,
                        FUTEX_WAIT,
                        current as i64,
                        0,
                        0,
                        0,
                    );
                }
                let sum = (*self.task).result.load(Ordering::Acquire);
                os_free(self.task.cast(), MAPPING);
                sum
            }
        }
    }
}

#[cfg(target_os = "windows")]
impl Worker {
    fn spawn(job: Job) -> Option<Self> {
        use crate::windows::CreateThread;
        const STACK_SIZE_PARAM_IS_A_RESERVATION: u32 = 0x10000;
        let task = crate::alloc(core::mem::size_of::<Task>()).cast::<Task>();
        if task.is_null() {
            return None;
        }
        // SAFETY: the OS owns the stack and the task allocation lives until join.
        unsafe {
            task.write(Task {
                job,
                result: AtomicI64::new(0),
            });
            let handle = CreateThread(
                core::ptr::null_mut(),
                STACK_SIZE,
                sangc_v2_rt_worker,
                task.cast(),
                STACK_SIZE_PARAM_IS_A_RESERVATION,
                core::ptr::null_mut(),
            );
            if handle == 0 {
                crate::free(task.cast());
                return None;
            }
            Some(Self { task, handle })
        }
    }

    fn join(self) -> i64 {
        use crate::windows::{CloseHandle, WaitForSingleObject};
        // SAFETY: a live handle and task from spawn, consumed exactly once.
        unsafe {
            if WaitForSingleObject(self.handle, u32::MAX) != 0 {
                fatal_message("parallel worker wait failed");
            }
            CloseHandle(self.handle);
            let result = (*self.task).result.load(Ordering::Acquire);
            crate::free(self.task.cast());
            result
        }
    }
}

fn parallel_sum(job: Job, workers: i64) -> i64 {
    let mut parts = job.parts(workers).unwrap_or_else(|e| fatal_message(e));
    let Some(first) = parts.next() else { return 0 };
    let mut handles: [Option<Worker>; MAX_WORKERS - 1] = [const { None }; MAX_WORKERS - 1];
    let mut sum = 0i64;
    for (slot, part) in handles.iter_mut().zip(parts) {
        *slot = Worker::spawn(part);
        if slot.is_none() {
            sum = sum.wrapping_add(part.run());
        }
    }
    sum = sum.wrapping_add(first.run());
    for worker in handles.into_iter().flatten() {
        sum = sum.wrapping_add(worker.join());
    }
    sum
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_par_sum(
    start: i64,
    end: i64,
    workers: i64,
    reduce: Reduce,
    fuel: i64,
) -> i64 {
    parallel_sum(Job::range(start, end, reduce, fuel), workers)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_par_sum_by(
    data: i64,
    workers: i64,
    reduce: Reduce,
    fuel: i64,
) -> i64 {
    // SAFETY: compiler-verified immutable borrow spans the entire operation.
    let job = unsafe { Job::buffer(data, sangc_v2_rt_buffer_len(data), reduce, fuel) };
    parallel_sum(job, workers)
}

#[no_mangle]
pub extern "C" fn sangc_v2_rt_par_sum_with(
    data: i64,
    start: i64,
    end: i64,
    workers: i64,
    reduce: Reduce,
    fuel: i64,
) -> i64 {
    // SAFETY: compiler-verified immutable borrow spans the entire operation.
    let job = unsafe { Job::range_with(start, end, data, reduce, fuel) };
    parallel_sum(job, workers)
}
