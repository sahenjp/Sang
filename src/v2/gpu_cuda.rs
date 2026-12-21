//! Dynamic CUDA Driver API backend for GPU-offloaded Turbo Hybrid Myers Levenshtein.
//! Loads `libcuda.so.1` at run time and executes the embedded PTX kernel.
//! Falls back to exact CPU Levenshtein for inputs exceeding 768 bytes per word,
//! containing non-ASCII bytes (>= 128), or when CUDA is unavailable.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

const PTX_SOURCE: &str = include_str!("gpu_myers.ptx");
const MAX_GPU_WORD_LEN: usize = 768;
// Cap pairs sent to GPU to keep host (~100 MB peak) and device (~79 MB) memory bounded
// and guarantee all pair/block indices fit safely in i32.
const MAX_GPU_PAIRS: u64 = 5_000_000;

fn gpu_strict_mode() -> bool {
    matches!(std::env::var("SANG_GPU_STRICT").as_deref(), Ok("1" | "true"))
}

fn gpu_trace_mode() -> bool {
    matches!(std::env::var("SANG_GPU_TRACE").as_deref(), Ok("1" | "true"))
}

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

type CuInitFn = unsafe extern "C" fn(c_uint) -> CuResult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuCtxCreateFn = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type CuCtxDestroyFn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPushCurrentFn = unsafe extern "C" fn(CuContext) -> CuResult;
type CuCtxPopCurrentFn = unsafe extern "C" fn(*mut CuContext) -> CuResult;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type CuMemAllocFn = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type CuMemFreeFn = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type CuMemcpyHtoDFn = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type CuMemsetD8Fn = unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CuResult;

struct CudaRuntime {
    ctx: CuContext,
    fn_build_peq: CuFunction,
    fn_myers_turbo: CuFunction,
    cu_ctx_push_current: CuCtxPushCurrentFn,
    cu_ctx_pop_current: CuCtxPopCurrentFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memcpy_htod: CuMemcpyHtoDFn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_memset_d8: CuMemsetD8Fn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_ctx_sync: CuCtxSynchronizeFn,
}

/// RAII guard that pushes the Sang CUDA context and pops it on drop,
/// preserving any pre-existing caller CUDA context on the thread.
struct ContextGuard {
    pop_fn: CuCtxPopCurrentFn,
}

impl ContextGuard {
    unsafe fn push(rt: &CudaRuntime) -> Result<Self, String> {
        check_cu((rt.cu_ctx_push_current)(rt.ctx), "cuCtxPushCurrent_v2")?;
        Ok(Self {
            pop_fn: rt.cu_ctx_pop_current,
        })
    }
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        let mut popped: CuContext = ptr::null_mut();
        unsafe {
            let _ = (self.pop_fn)(&mut popped);
        }
    }
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

static CUDA_RT: OnceLock<Result<Mutex<CudaRuntime>, String>> = OnceLock::new();

fn check_cu(rc: CuResult, op: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{op} failed with CUDA error {rc}"))
    }
}

/// RAII guard for CUDA device allocations so early returns never leak VRAM.
struct DeviceBuf {
    ptr: CuDevicePtr,
    free_fn: CuMemFreeFn,
}

impl DeviceBuf {
    unsafe fn alloc(rt: &CudaRuntime, bytes: usize) -> Result<Self, String> {
        let mut ptr: CuDevicePtr = 0;
        check_cu((rt.cu_mem_alloc)(&mut ptr, bytes.max(1)), "cuMemAlloc_v2")?;
        Ok(Self {
            ptr,
            free_fn: rt.cu_mem_free,
        })
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.free_fn)(self.ptr);
            }
        }
    }
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    const {
        assert!(std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>());
    }
    let cname = CString::new(name).unwrap();
    let sym = dlsym(handle, cname.as_ptr());
    if sym.is_null() {
        return Err(format!("missing CUDA symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&sym))
}

#[cfg(unix)]
fn init_cuda() -> Result<Mutex<CudaRuntime>, String> {
    unsafe {
        let lib_name = CString::new("libcuda.so.1").unwrap();
        // RTLD_NOW = 2, RTLD_LOCAL = 0 on Linux
        let handle = dlopen(lib_name.as_ptr(), 2);
        if handle.is_null() {
            return Err("libcuda.so.1 not available on this host".to_string());
        }
        let cu_init: CuInitFn = load_sym(handle, "cuInit")?;
        let cu_device_get: CuDeviceGetFn = load_sym(handle, "cuDeviceGet")?;
        let cu_ctx_create: CuCtxCreateFn = load_sym(handle, "cuCtxCreate_v2")?;
        let cu_ctx_destroy: CuCtxDestroyFn = load_sym(handle, "cuCtxDestroy_v2")?;
        let cu_ctx_push_current: CuCtxPushCurrentFn = load_sym(handle, "cuCtxPushCurrent_v2")?;
        let cu_ctx_pop_current: CuCtxPopCurrentFn = load_sym(handle, "cuCtxPopCurrent_v2")?;
        let cu_module_load_data: CuModuleLoadDataFn = load_sym(handle, "cuModuleLoadData")?;
        let cu_module_get_function: CuModuleGetFunctionFn =
            load_sym(handle, "cuModuleGetFunction")?;
        let cu_mem_alloc: CuMemAllocFn = load_sym(handle, "cuMemAlloc_v2")?;
        let cu_mem_free: CuMemFreeFn = load_sym(handle, "cuMemFree_v2")?;
        let cu_memcpy_htod: CuMemcpyHtoDFn = load_sym(handle, "cuMemcpyHtoD_v2")?;
        let cu_memcpy_dtoh: CuMemcpyDtoHFn = load_sym(handle, "cuMemcpyDtoH_v2")?;
        let cu_memset_d8: CuMemsetD8Fn = load_sym(handle, "cuMemsetD8_v2")?;
        let cu_launch_kernel: CuLaunchKernelFn = load_sym(handle, "cuLaunchKernel")?;
        let cu_ctx_sync: CuCtxSynchronizeFn = load_sym(handle, "cuCtxSynchronize")?;

        check_cu(cu_init(0), "cuInit")?;
        let mut dev: CuDevice = 0;
        check_cu(cu_device_get(&mut dev, 0), "cuDeviceGet")?;
        let mut ctx: CuContext = ptr::null_mut();
        check_cu(cu_ctx_create(&mut ctx, 0, dev), "cuCtxCreate_v2")?;
        let init_module = || -> Result<(CuFunction, CuFunction), String> {
            let ptx_c = CString::new(PTX_SOURCE).map_err(|_| "invalid PTX NUL".to_string())?;
            let mut module: CuModule = ptr::null_mut();
            check_cu(
                cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            let mut fn_build_peq: CuFunction = ptr::null_mut();
            let name_peq = CString::new("build_peq_u32").unwrap();
            check_cu(
                cu_module_get_function(&mut fn_build_peq, module, name_peq.as_ptr()),
                "cuModuleGetFunction(build_peq_u32)",
            )?;
            let mut fn_myers_turbo: CuFunction = ptr::null_mut();
            let name_myers = CString::new("myers_turbo_kernel").unwrap();
            check_cu(
                cu_module_get_function(&mut fn_myers_turbo, module, name_myers.as_ptr()),
                "cuModuleGetFunction(myers_turbo_kernel)",
            )?;
            Ok((fn_build_peq, fn_myers_turbo))
        };
        let (fn_build_peq, fn_myers_turbo) = match init_module() {
            Ok(fns) => {
                // Restore the caller's previous context after cuCtxCreate_v2 made `ctx` current.
                let mut popped: CuContext = ptr::null_mut();
                let _ = cu_ctx_pop_current(&mut popped);
                fns
            }
            Err(err) => {
                let mut popped: CuContext = ptr::null_mut();
                let _ = cu_ctx_pop_current(&mut popped);
                let _ = cu_ctx_destroy(ctx);
                return Err(err);
            }
        };

        Ok(Mutex::new(CudaRuntime {
            ctx,
            fn_build_peq,
            fn_myers_turbo,
            cu_ctx_push_current,
            cu_ctx_pop_current,
            cu_mem_alloc,
            cu_mem_free,
            cu_memcpy_htod,
            cu_memcpy_dtoh,
            cu_memset_d8,
            cu_launch_kernel,
            cu_ctx_sync,
        }))
    }
}

#[cfg(not(unix))]
fn init_cuda() -> Result<Mutex<CudaRuntime>, String> {
    Err("CUDA GPU offload is only supported on Unix hosts".to_string())
}

/// Exact 1-row Wagner-Fischer CPU fallback for arbitrary byte sequences and lengths.
fn cpu_levenshtein_sum(words: &[&[u8]], iters: i64) -> i64 {
    let max_len = words.iter().map(|w| w.len()).max().unwrap_or(0);
    let mut row = vec![0usize; max_len + 1];
    let mut last_sum = 0i64;
    for _ in 0..iters {
        let mut sum = 0i64;
        for i in 0..words.len() {
            for j in (i + 1)..words.len() {
                let (s1, s2) = if words[i].len() <= words[j].len() {
                    (words[i], words[j])
                } else {
                    (words[j], words[i])
                };
                let m = s1.len();
                for (k, slot) in row.iter_mut().take(m + 1).enumerate() {
                    *slot = k;
                }
                for (r, &c2) in s2.iter().enumerate() {
                    let mut prev_diag = r;
                    row[0] = r + 1;
                    for (c, &c1) in s1.iter().enumerate() {
                        let up = row[c + 1];
                        let left = row[c];
                        let cost = usize::from(c1 != c2);
                        row[c + 1] = (up + 1).min(left + 1).min(prev_diag + cost);
                        prev_diag = up;
                    }
                }
                sum = sum.wrapping_add(row[m] as i64);
            }
        }
        last_sum = sum;
    }
    last_sum
}

pub fn gpu_levenshtein_sum(text: &[u8], iters: i64) -> Result<i64, String> {
    if iters <= 0 {
        return Ok(0);
    }
    let mut offs: Vec<i32> = Vec::new();
    let mut lens: Vec<i32> = Vec::new();
    let mut words: Vec<&[u8]> = Vec::new();
    let mut start = 0usize;
    let mut max_word_len = 0usize;
    let mut ascii_only = true;
    for (p, &b) in text.iter().enumerate() {
        if b >= 128 {
            ascii_only = false;
        }
        if b == b'\n' {
            if p > start {
                let wlen = p - start;
                max_word_len = max_word_len.max(wlen);
                offs.push(start as i32);
                lens.push(wlen as i32);
                words.push(&text[start..p]);
            }
            start = p + 1;
        }
    }
    if start < text.len() {
        let wlen = text.len() - start;
        max_word_len = max_word_len.max(wlen);
        offs.push(start as i32);
        lens.push(wlen as i32);
        words.push(&text[start..]);
    }
    let fallback = |reason: &str| -> Result<i64, String> {
        if gpu_strict_mode() {
            return Err(format!("SANG_GPU_STRICT: GPU execution required ({reason})"));
        }
        if gpu_trace_mode() {
            eprintln!("[sang-gpu] backend=cpu fallback={reason}");
        }
        Ok(cpu_levenshtein_sum(&words, iters))
    };

    let count = match i32::try_from(offs.len()) {
        Ok(c) if c >= 2 => c,
        Ok(_) => return Ok(0),
        Err(_) => return fallback("word count exceeds i32::MAX"),
    };
    let total_pairs = (count as u64) * ((count as u64) - 1) / 2;

    // Fall back to exact CPU implementation when input exceeds GPU/i32 bounds
    // (non-ASCII, >768B word, >2GiB text, or >MAX_GPU_PAIRS).
    if !ascii_only {
        return fallback("non-ASCII input");
    }
    if max_word_len > MAX_GPU_WORD_LEN {
        return fallback("word length exceeds 768 bytes");
    }
    if text.len() > i32::MAX as usize {
        return fallback("text length exceeds i32::MAX");
    }
    if total_pairs > MAX_GPU_PAIRS {
        return fallback("pair count exceeds MAX_GPU_PAIRS");
    }

    let rt_lock = match CUDA_RT.get_or_init(init_cuda) {
        Ok(lock) => lock,
        Err(err) => return fallback(err),
    };

    match run_cuda_myers(rt_lock, text, &offs, &lens, count, iters) {
        Ok(sum) => {
            if gpu_trace_mode() {
                eprintln!("[sang-gpu] backend=cuda pairs={total_pairs}");
            }
            Ok(sum)
        }
        Err(err) => fallback(&err),
    }
}

fn run_cuda_myers(
    rt_lock: &Mutex<CudaRuntime>,
    text: &[u8],
    offs: &[i32],
    lens: &[i32],
    count: i32,
    iters: i64,
) -> Result<i64, String> {

    let mut short_pairs: Vec<(i32, i32, i32)> = Vec::new();
    let mut long_pairs: Vec<(i32, i32, i32)> = Vec::new();
    for i in 0..count {
        for j in (i + 1)..count {
            let (pat, txt) = if lens[i as usize] <= lens[j as usize] {
                (i, j)
            } else {
                (j, i)
            };
            let m = lens[pat as usize];
            let n = lens[txt as usize];
            if m <= 64 {
                short_pairs.push((pat, txt, n));
            } else {
                long_pairs.push((pat, txt, n));
            }
        }
    }
    // Sort descending by text length so warps execute uniform loop bounds.
    short_pairs.sort_unstable_by(|a, b| b.2.cmp(&a.2));
    long_pairs.sort_unstable_by(|a, b| b.2.cmp(&a.2));

    let s_pat: Vec<i32> = short_pairs.iter().map(|x| x.0).collect();
    let s_txt: Vec<i32> = short_pairs.iter().map(|x| x.1).collect();
    drop(short_pairs);
    let l_pat: Vec<i32> = long_pairs.iter().map(|x| x.0).collect();
    let l_txt: Vec<i32> = long_pairs.iter().map(|x| x.1).collect();
    drop(long_pairs);
    let ns = i32::try_from(s_pat.len()).map_err(|_| "short pair count overflow".to_string())?;
    let nl = i32::try_from(l_pat.len()).map_err(|_| "long pair count overflow".to_string())?;

    let rt = rt_lock.lock().map_err(|_| "CUDA mutex poisoned".to_string())?;

    unsafe {
        let _ctx_guard = ContextGuard::push(&rt)?;
        let peq_bytes = (count as usize) * 24 * 128 * 4;
        let d_bytes = DeviceBuf::alloc(&rt, text.len())?;
        let d_offs = DeviceBuf::alloc(&rt, offs.len() * 4)?;
        let d_lens = DeviceBuf::alloc(&rt, lens.len() * 4)?;
        let d_sp = DeviceBuf::alloc(&rt, (s_pat.len() * 4).max(4))?;
        let d_st = DeviceBuf::alloc(&rt, (s_txt.len() * 4).max(4))?;
        let d_lp = DeviceBuf::alloc(&rt, (l_pat.len() * 4).max(4))?;
        let d_lt = DeviceBuf::alloc(&rt, (l_txt.len() * 4).max(4))?;
        let d_peq = DeviceBuf::alloc(&rt, peq_bytes)?;
        let d_sum = DeviceBuf::alloc(&rt, 16)?;

        check_cu(
            (rt.cu_memcpy_htod)(d_bytes.ptr, text.as_ptr() as *const c_void, text.len()),
            "cuMemcpyHtoD(bytes)",
        )?;
        check_cu(
            (rt.cu_memcpy_htod)(d_offs.ptr, offs.as_ptr() as *const c_void, offs.len() * 4),
            "cuMemcpyHtoD(offs)",
        )?;
        check_cu(
            (rt.cu_memcpy_htod)(d_lens.ptr, lens.as_ptr() as *const c_void, lens.len() * 4),
            "cuMemcpyHtoD(lens)",
        )?;
        if !s_pat.is_empty() {
            check_cu(
                (rt.cu_memcpy_htod)(d_sp.ptr, s_pat.as_ptr() as *const c_void, s_pat.len() * 4),
                "cuMemcpyHtoD(s_pat)",
            )?;
            check_cu(
                (rt.cu_memcpy_htod)(d_st.ptr, s_txt.as_ptr() as *const c_void, s_txt.len() * 4),
                "cuMemcpyHtoD(s_txt)",
            )?;
        }
        if !l_pat.is_empty() {
            check_cu(
                (rt.cu_memcpy_htod)(d_lp.ptr, l_pat.as_ptr() as *const c_void, l_pat.len() * 4),
                "cuMemcpyHtoD(l_pat)",
            )?;
            check_cu(
                (rt.cu_memcpy_htod)(d_lt.ptr, l_txt.as_ptr() as *const c_void, l_txt.len() * 4),
                "cuMemcpyHtoD(l_txt)",
            )?;
        }

        let long_blocks = (nl + 1) / 2;
        let short_blocks = (ns + 63) / 64;
        let total_blocks = (long_blocks + short_blocks) as c_uint;

        let mut p_bytes = d_bytes.ptr;
        let mut p_offs = d_offs.ptr;
        let mut p_lens = d_lens.ptr;
        let mut p_peq = d_peq.ptr;
        let mut p_lp = d_lp.ptr;
        let mut p_lt = d_lt.ptr;
        let mut p_sp = d_sp.ptr;
        let mut p_st = d_st.ptr;
        let mut p_sum = d_sum.ptr;

        let mut count_arg = count;
        let mut peq_params: [*mut c_void; 5] = [
            &mut p_bytes as *mut _ as *mut c_void,
            &mut p_offs as *mut _ as *mut c_void,
            &mut p_lens as *mut _ as *mut c_void,
            &mut count_arg as *mut _ as *mut c_void,
            &mut p_peq as *mut _ as *mut c_void,
        ];
        // Build Peq once per call; alternating sum slots avoid per-iter memset.
        check_cu((rt.cu_memset_d8)(d_sum.ptr, 0, 16), "cuMemsetD8(sums)")?;
        check_cu(
            (rt.cu_launch_kernel)(
                rt.fn_build_peq,
                count as c_uint,
                24,
                1,
                128,
                1,
                1,
                0,
                ptr::null_mut(),
                peq_params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel(build_peq_u32)",
        )?;

        for iter in 0..iters {
            let mut nl_arg = nl;
            let mut lb_arg = long_blocks;
            let mut ns_arg = ns;
            let mut iter_arg = (iter & 1) as c_int;
            let mut myers_params: [*mut c_void; 13] = [
                &mut p_bytes as *mut _ as *mut c_void,
                &mut p_offs as *mut _ as *mut c_void,
                &mut p_lens as *mut _ as *mut c_void,
                &mut p_peq as *mut _ as *mut c_void,
                &mut p_lp as *mut _ as *mut c_void,
                &mut p_lt as *mut _ as *mut c_void,
                &mut nl_arg as *mut _ as *mut c_void,
                &mut lb_arg as *mut _ as *mut c_void,
                &mut p_sp as *mut _ as *mut c_void,
                &mut p_st as *mut _ as *mut c_void,
                &mut ns_arg as *mut _ as *mut c_void,
                &mut p_sum as *mut _ as *mut c_void,
                &mut iter_arg as *mut _ as *mut c_void,
            ];
            check_cu(
                (rt.cu_launch_kernel)(
                    rt.fn_myers_turbo,
                    total_blocks,
                    1,
                    1,
                    64,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    myers_params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel(myers_turbo_kernel)",
            )?;
        }
        check_cu((rt.cu_ctx_sync)(), "cuCtxSynchronize")?;

        let last_slot = d_sum.ptr + (((iters - 1) & 1) as u64) * 8;
        let mut h_sum: u64 = 0;
        check_cu(
            (rt.cu_memcpy_dtoh)(&mut h_sum as *mut _ as *mut c_void, last_slot, 8),
            "cuMemcpyDtoH(sum)",
        )?;

        Ok(h_sum as i64)
    }
}
