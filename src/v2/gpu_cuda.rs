//! Dynamic CUDA Driver API backend for GPU-offloaded Turbo Hybrid Myers Levenshtein.
//! Loads `libcuda.so.1` at run time and executes the embedded PTX kernel.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;
use std::sync::{Mutex, OnceLock};

const PTX_SOURCE: &str = include_str!("gpu_myers.ptx");

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

type CuInitFn = unsafe extern "C" fn(c_uint) -> CuResult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type CuCtxCreateFn = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type CuCtxSetCurrentFn = unsafe extern "C" fn(CuContext) -> CuResult;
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
    cu_ctx_set_current: CuCtxSetCurrentFn,
    cu_mem_alloc: CuMemAllocFn,
    cu_mem_free: CuMemFreeFn,
    cu_memcpy_htod: CuMemcpyHtoDFn,
    cu_memcpy_dtoh: CuMemcpyDtoHFn,
    cu_memset_d8: CuMemsetD8Fn,
    cu_launch_kernel: CuLaunchKernelFn,
    cu_ctx_sync: CuCtxSynchronizeFn,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

static CUDA_RT: OnceLock<Result<Mutex<CudaRuntime>, String>> = OnceLock::new();

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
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
        let cu_ctx_set_current: CuCtxSetCurrentFn = load_sym(handle, "cuCtxSetCurrent")?;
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

        if cu_init(0) != 0 {
            return Err("cuInit failed".to_string());
        }
        let mut dev: CuDevice = 0;
        if cu_device_get(&mut dev, 0) != 0 {
            return Err("cuDeviceGet(0) failed".to_string());
        }
        let mut ctx: CuContext = ptr::null_mut();
        if cu_ctx_create(&mut ctx, 0, dev) != 0 {
            return Err("cuCtxCreate_v2 failed".to_string());
        }
        let ptx_c = CString::new(PTX_SOURCE).map_err(|_| "invalid PTX NUL".to_string())?;
        let mut module: CuModule = ptr::null_mut();
        let rc = cu_module_load_data(&mut module, ptx_c.as_ptr() as *const c_void);
        if rc != 0 {
            return Err(format!("cuModuleLoadData failed with {rc}"));
        }
        let mut fn_build_peq: CuFunction = ptr::null_mut();
        let name_peq = CString::new("build_peq_u32").unwrap();
        if cu_module_get_function(&mut fn_build_peq, module, name_peq.as_ptr()) != 0 {
            return Err("cuModuleGetFunction(build_peq_u32) failed".to_string());
        }
        let mut fn_myers_turbo: CuFunction = ptr::null_mut();
        let name_myers = CString::new("myers_turbo_kernel").unwrap();
        if cu_module_get_function(&mut fn_myers_turbo, module, name_myers.as_ptr()) != 0 {
            return Err("cuModuleGetFunction(myers_turbo_kernel) failed".to_string());
        }

        Ok(Mutex::new(CudaRuntime {
            ctx,
            fn_build_peq,
            fn_myers_turbo,
            cu_ctx_set_current,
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

pub fn gpu_levenshtein_sum(text: &[u8], iters: i64) -> Result<i64, String> {
    if iters <= 0 {
        return Ok(0);
    }
    let mut offs: Vec<i32> = Vec::new();
    let mut lens: Vec<i32> = Vec::new();
    let mut start = 0usize;
    for (p, &b) in text.iter().enumerate() {
        if b == b'\n' {
            if p > start {
                offs.push(start as i32);
                lens.push((p - start) as i32);
            }
            start = p + 1;
        }
    }
    if start < text.len() {
        offs.push(start as i32);
        lens.push((text.len() - start) as i32);
    }
    let count = offs.len() as i32;
    if count < 2 {
        return Ok(0);
    }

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
    let l_pat: Vec<i32> = long_pairs.iter().map(|x| x.0).collect();
    let l_txt: Vec<i32> = long_pairs.iter().map(|x| x.1).collect();
    let ns = s_pat.len() as i32;
    let nl = l_pat.len() as i32;

    let rt_lock = CUDA_RT.get_or_init(init_cuda).as_ref().map_err(|e| e.clone())?;
    let rt = rt_lock.lock().map_err(|_| "CUDA mutex poisoned".to_string())?;

    unsafe {
        (rt.cu_ctx_set_current)(rt.ctx);
        let mut d_bytes: CuDevicePtr = 0;
        let mut d_offs: CuDevicePtr = 0;
        let mut d_lens: CuDevicePtr = 0;
        let mut d_sp: CuDevicePtr = 0;
        let mut d_st: CuDevicePtr = 0;
        let mut d_lp: CuDevicePtr = 0;
        let mut d_lt: CuDevicePtr = 0;
        let mut d_peq: CuDevicePtr = 0;
        let mut d_sum: CuDevicePtr = 0;

        let peq_bytes = (count as usize) * 24 * 128 * 4;
        (rt.cu_mem_alloc)(&mut d_bytes, text.len().max(1));
        (rt.cu_mem_alloc)(&mut d_offs, offs.len() * 4);
        (rt.cu_mem_alloc)(&mut d_lens, lens.len() * 4);
        (rt.cu_mem_alloc)(&mut d_sp, (s_pat.len() * 4).max(4));
        (rt.cu_mem_alloc)(&mut d_st, (s_txt.len() * 4).max(4));
        (rt.cu_mem_alloc)(&mut d_lp, (l_pat.len() * 4).max(4));
        (rt.cu_mem_alloc)(&mut d_lt, (l_txt.len() * 4).max(4));
        (rt.cu_mem_alloc)(&mut d_peq, peq_bytes);
        (rt.cu_mem_alloc)(&mut d_sum, 8);

        (rt.cu_memcpy_htod)(d_bytes, text.as_ptr() as *const c_void, text.len());
        (rt.cu_memcpy_htod)(d_offs, offs.as_ptr() as *const c_void, offs.len() * 4);
        (rt.cu_memcpy_htod)(d_lens, lens.as_ptr() as *const c_void, lens.len() * 4);
        if !s_pat.is_empty() {
            (rt.cu_memcpy_htod)(d_sp, s_pat.as_ptr() as *const c_void, s_pat.len() * 4);
            (rt.cu_memcpy_htod)(d_st, s_txt.as_ptr() as *const c_void, s_txt.len() * 4);
        }
        if !l_pat.is_empty() {
            (rt.cu_memcpy_htod)(d_lp, l_pat.as_ptr() as *const c_void, l_pat.len() * 4);
            (rt.cu_memcpy_htod)(d_lt, l_txt.as_ptr() as *const c_void, l_txt.len() * 4);
        }

        let long_blocks = (nl + 1) / 2;
        let short_blocks = (ns + 63) / 64;
        let total_blocks = (long_blocks + short_blocks) as c_uint;

        for _ in 0..iters {
            (rt.cu_memset_d8)(d_sum, 0, 8);
            let mut count_arg = count;
            let mut peq_params: [*mut c_void; 5] = [
                &mut d_bytes as *mut _ as *mut c_void,
                &mut d_offs as *mut _ as *mut c_void,
                &mut d_lens as *mut _ as *mut c_void,
                &mut count_arg as *mut _ as *mut c_void,
                &mut d_peq as *mut _ as *mut c_void,
            ];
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
            );

            let mut nl_arg = nl;
            let mut lb_arg = long_blocks;
            let mut ns_arg = ns;
            let mut myers_params: [*mut c_void; 12] = [
                &mut d_bytes as *mut _ as *mut c_void,
                &mut d_offs as *mut _ as *mut c_void,
                &mut d_lens as *mut _ as *mut c_void,
                &mut d_peq as *mut _ as *mut c_void,
                &mut d_lp as *mut _ as *mut c_void,
                &mut d_lt as *mut _ as *mut c_void,
                &mut nl_arg as *mut _ as *mut c_void,
                &mut lb_arg as *mut _ as *mut c_void,
                &mut d_sp as *mut _ as *mut c_void,
                &mut d_st as *mut _ as *mut c_void,
                &mut ns_arg as *mut _ as *mut c_void,
                &mut d_sum as *mut _ as *mut c_void,
            ];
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
            );
        }
        (rt.cu_ctx_sync)();

        let mut h_sum: u64 = 0;
        (rt.cu_memcpy_dtoh)(&mut h_sum as *mut _ as *mut c_void, d_sum, 8);

        (rt.cu_mem_free)(d_bytes);
        (rt.cu_mem_free)(d_offs);
        (rt.cu_mem_free)(d_lens);
        (rt.cu_mem_free)(d_sp);
        (rt.cu_mem_free)(d_st);
        (rt.cu_mem_free)(d_lp);
        (rt.cu_mem_free)(d_lt);
        (rt.cu_mem_free)(d_peq);
        (rt.cu_mem_free)(d_sum);

        Ok(h_sum as i64)
    }
}
