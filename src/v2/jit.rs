use super::cranelift_backend::{
    self, Backend, ARG_SYMBOL, BUFFER_ALLOC_SYMBOL, BUFFER_FREE_SYMBOL, BUFFER_LEN_SYMBOL,
    BUFFER_LOAD_SYMBOL, BUFFER_STORE_SYMBOL, CALL_STACK_BUDGET_BYTES, EFFECT_ABORT_SYMBOL,
    EFFECT_FIND_SYMBOL, EFFECT_PENDING_SYMBOL, EFFECT_POP_SYMBOL, EFFECT_PUSH_SYMBOL,
    EFFECT_TAKE_SYMBOL, READ_BYTE_SYMBOL, RUNTIME_ERROR_CALL_DEPTH, RUNTIME_ERROR_SYMBOL,
    RUNTIME_ERROR_UNHANDLED_EFFECT, WRITE_BYTE_SYMBOL,
};
use super::error::{Error, Result};
use super::hir::{ExternSignature, HirProgram};
use super::hir::{FRAME_EFFECT_WORD, FRAME_PREV_WORD};
use super::mir::MirProgram;
use cranelift_codegen::ir::{self, types, InstBuilder};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
use std::io::{self, BufRead, Read, Write};

#[path = "buffer.rs"]
pub(super) mod buffer;
use buffer::*;

#[path = "cpu.rs"]
pub mod cpu;

#[path = "parallel.rs"]
mod parallel;
#[path = "string_search.rs"]
mod string_search;

unsafe fn cstr_bytes<'a>(s: *const u8) -> &'a [u8] {
    unsafe { bytes(s as i64) }
}

thread_local! {
    static JIT_ARGS: RefCell<Vec<CString>> = const { RefCell::new(Vec::new()) };
}

/// One dynamic handler stack per thread, so parallel tests never see each
/// other's frames. Frames themselves live in the JIT'd function's stack.
#[derive(Default)]
struct HandlerState {
    head: i64,
    abort_frame: i64,
    abort_value: i64,
}

thread_local! {
    static HANDLERS: RefCell<HandlerState> = RefCell::new(HandlerState::default());
}

/// Reads or writes one word of a handler frame the JIT'd code allocated.
///
/// # Safety
/// `frame` must be a live handler frame created by `HandlerEnter` in a
/// function that is still executing on this thread.
unsafe fn frame_word(frame: i64, word: usize) -> *mut i64 {
    unsafe { (frame as *mut i64).add(word) }
}

extern "C" fn sangc_effect_push(frame: i64) {
    HANDLERS.with(|state| {
        let mut state = state.borrow_mut();
        // SAFETY: the caller allocated this frame in its own stack.
        unsafe { frame_word(frame, FRAME_PREV_WORD).write(state.head) };
        state.head = frame;
    });
}

extern "C" fn sangc_effect_pop(frame: i64) {
    HANDLERS.with(|state| {
        let mut state = state.borrow_mut();
        // SAFETY: the frame was pushed by `sangc_effect_push` and is still live.
        state.head = unsafe { frame_word(frame, FRAME_PREV_WORD).read() };
    });
}

extern "C" fn sangc_effect_find(effect: i64) -> i64 {
    HANDLERS.with(|state| {
        let state = state.borrow();
        let mut frame = state.head;
        while frame != 0 {
            // SAFETY: every frame on the chain is live for the enclosing call.
            let found = unsafe { frame_word(frame, FRAME_EFFECT_WORD).read() };
            if found == effect {
                return frame;
            }
            frame = unsafe { frame_word(frame, FRAME_PREV_WORD).read() };
        }
        0
    })
}

extern "C" fn sangc_effect_pending() -> i64 {
    HANDLERS.with(|state| state.borrow().abort_frame)
}

extern "C" fn sangc_effect_abort(frame: i64, value: i64) {
    HANDLERS.with(|state| {
        let mut state = state.borrow_mut();
        state.abort_frame = frame;
        state.abort_value = value;
    });
}

extern "C" fn sangc_effect_take() -> i64 {
    HANDLERS.with(|state| {
        let mut state = state.borrow_mut();
        let value = state.abort_value;
        state.abort_frame = 0;
        state.abort_value = 0;
        value
    })
}

extern "C" fn sangc_runtime_error(code: i64) {
    runtime_exit(match code {
        1 => "division by zero",
        2 => "integer division overflow",
        RUNTIME_ERROR_CALL_DEPTH => "maximum call depth exceeded",
        RUNTIME_ERROR_UNHANDLED_EFFECT => "unhandled effect",
        _ => runtime_exit(&format!("unknown runtime error {code}")),
    })
}

fn runtime_exit(message: &str) -> ! {
    // Only the first fault prints a diagnostic and terminates the process.
    static EXITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if EXITING.swap(true, std::sync::atomic::Ordering::Relaxed) {
        loop {
            std::thread::park();
        }
    }
    let _ = io::stdout().flush();
    eprintln!("sang runtime error: {message}");
    let _ = io::stderr().flush();
    std::process::exit(1)
}

// The shared buffer runtime requests nonzero multiples of eight, checked
// against isize::MAX, and pairs each allocation with its original byte size.
fn os_alloc(size: usize) -> *mut u8 {
    let layout =
        Layout::from_size_align(size, 8).unwrap_or_else(|_| runtime_exit("invalid buffer size"));
    unsafe { alloc_zeroed(layout) }
}

fn os_free(data: *mut u8, size: usize) {
    let layout =
        Layout::from_size_align(size, 8).unwrap_or_else(|_| runtime_exit("invalid buffer size"));
    unsafe { dealloc(data, layout) }
}

fn buffer_alloc_zeroed(size: usize) -> *mut u8 {
    os_alloc(size)
}

fn buffer_free_mem(data: *mut u8, size: usize) {
    os_free(data, size)
}

fn parse_integer_argument(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let digits = if matches!(bytes.first(), Some(b'+' | b'-')) {
        &bytes[1..]
    } else {
        bytes
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.parse::<i64>().ok()
}

// Moving a CString in this arena leaves its backing bytes at a stable address.
thread_local! {
    static STRINGS: RefCell<Vec<CString>> = const { RefCell::new(Vec::new()) };
}

fn keep_string(value: CString) -> i64 {
    let ptr = value.as_ptr() as i64;
    STRINGS.with(|arena| arena.borrow_mut().push(value));
    ptr
}

// SAFETY: MIR checks each string operand. Literals live in the borrowed MIR
// and runtime strings are rooted in JIT_ARGS or the current string region.
unsafe fn bytes<'a>(ptr: i64) -> &'a [u8] {
    unsafe { std::ffi::CStr::from_ptr(ptr as *const _).to_bytes() }
}

extern "C" fn args_len() -> i64 {
    JIT_ARGS.with(|args| args.borrow().len() as i64)
}

extern "C" fn arg_at(index: i64) -> i64 {
    JIT_ARGS.with(|args| {
        args.borrow()
            .get(index as usize)
            .unwrap_or_else(|| runtime_exit("arg_at index out of bounds"))
            .as_ptr() as i64
    })
}

extern "C" fn str_count_byte(s: i64, byte: i64) -> i64 {
    unsafe { bytes(s) }
        .iter()
        .filter(|&&b| b == byte as u8)
        .count() as i64
}

extern "C" fn str_mark() -> i64 {
    STRINGS.with(|arena| arena.borrow().len() as i64)
}

extern "C" fn str_keep(mut mark: i64, value: i64, words: i64) -> i64 {
    // SAFETY: MIR supplies either one scalar or a fully initialized
    // aggregate snapshot with its static layout size in words.
    let roots = if words == 0 {
        std::slice::from_ref(&value)
    } else {
        unsafe { std::slice::from_raw_parts(value as *const i64, words as usize) }
    };
    STRINGS.with(|arena| {
        let mut arena = arena.borrow_mut();
        for &ptr in roots {
            let start = mark as usize;
            if let Some(i) = arena[start..].iter().position(|s| s.as_ptr() as i64 == ptr) {
                arena.swap(start, start + i);
                mark += 1;
            }
        }
        mark
    })
}

extern "C" fn str_reset(mark: i64) -> i64 {
    STRINGS.with(|arena| arena.borrow_mut().truncate(mark as usize));
    0
}

extern "C" fn str_len(s: i64) -> i64 {
    unsafe { bytes(s).len() as i64 }
}

extern "C" fn str_byte_at(s: i64, idx: i64) -> i64 {
    if idx < 0 {
        runtime_exit("str_byte_at index out of bounds");
    }
    let target = idx as usize;
    let ptr = s as *const u8;
    // SAFETY: MIR guarantees `s` is a valid NUL-terminated string.
    // Scanning stops at the first NUL byte or at `target`.
    unsafe {
        let mut i = 0;
        while i <= target {
            let b = *ptr.add(i);
            if b == 0 {
                runtime_exit("str_byte_at index out of bounds");
            }
            if i == target {
                return i64::from(b);
            }
            i += 1;
        }
    }
    runtime_exit("str_byte_at index out of bounds")
}

extern "C" fn int_to_str(n: i64) -> i64 {
    keep_string(CString::new(n.to_string()).unwrap())
}

extern "C" fn parse_int(s: i64, out: *mut [i64; 2]) {
    let result = std::str::from_utf8(unsafe { bytes(s) })
        .ok()
        .and_then(|text| text.parse::<i64>().ok())
        .ok_or("invalid integer");
    write_result(out, result);
}

extern "C" fn str_eq(a: i64, b: i64) -> i64 {
    if a == b {
        return 1;
    }
    let mut pa = a as *const u8;
    let mut pb = b as *const u8;
    // SAFETY: MIR guarantees both `a` and `b` are valid NUL-terminated strings.
    unsafe {
        loop {
            let ba = *pa;
            let bb = *pb;
            if ba != bb {
                return 0;
            }
            if ba == 0 {
                return 1;
            }
            pa = pa.add(1);
            pb = pb.add(1);
        }
    }
}

extern "C" fn str_concat(a: i64, b: i64) -> i64 {
    let data = unsafe { [bytes(a), bytes(b)].concat() };
    keep_string(CString::new(data).expect("NUL-free operands"))
}

extern "C" fn str_slice(s: i64, start: i64, end: i64) -> i64 {
    let data = unsafe { bytes(s) }
        .get(start as usize..end as usize)
        .unwrap_or_else(|| runtime_exit("str_slice bounds out of range"));
    keep_string(CString::new(data).expect("NUL-free operand"))
}

fn write_result(out: *mut [i64; 2], result: std::result::Result<i64, &'static str>) {
    let words = match result {
        Ok(value) => [0, value],
        Err(message) => [1, keep_string(CString::new(message).unwrap())],
    };
    // SAFETY: the caller supplies a two-word Result slot.
    unsafe { out.write(words) };
}

fn file_path(path: &[u8]) -> Option<&std::path::Path> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Some(std::path::Path::new(std::ffi::OsStr::from_bytes(path)))
    }
    #[cfg(not(unix))]
    std::str::from_utf8(path).ok().map(std::path::Path::new)
}

extern "C" fn read_file(path: i64, out: *mut [i64; 2]) {
    let result = file_path(unsafe { bytes(path) })
        .and_then(|p| std::fs::read(p).ok())
        .ok_or("read_file failed")
        .and_then(|data| CString::new(data).map_err(|_| "file contains NUL"))
        .map(keep_string);
    write_result(out, result);
}

fn read_line_bytes(mut input: impl BufRead) -> std::result::Result<CString, &'static str> {
    let mut line = Vec::new();
    let mut invalid = false;
    loop {
        let chunk = match input.fill_buf() {
            Ok([]) => break,
            Ok(chunk) => chunk,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("stdin read failed"),
        };
        let newline = chunk.iter().position(|&byte| byte == b'\n');
        let used = newline.map_or(chunk.len(), |i| i + 1);
        if !invalid {
            if chunk[..used].contains(&0) {
                // Drop even a large prefix and drain to LF without accumulating the tail.
                line = Vec::new();
                invalid = true;
            } else {
                line.extend_from_slice(&chunk[..used]);
            }
        }
        input.consume(used);
        if newline.is_some() {
            break;
        }
    }
    if invalid {
        return Err("line contains NUL");
    }
    CString::new(line).map_err(|_| "line contains NUL")
}

extern "C" fn read_line(out: *mut [i64; 2]) {
    io::stdout()
        .flush()
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    write_result(out, read_line_bytes(io::stdin().lock()).map(keep_string));
}

extern "C" fn write_file(path: i64, content: i64, out: *mut [i64; 2]) {
    let data = unsafe { bytes(content) };
    let result = file_path(unsafe { bytes(path) })
        .and_then(|p| std::fs::write(p, data).ok())
        .map(|()| data.len() as i64)
        .ok_or("write_file failed");
    write_result(out, result);
}

extern "C" fn sangc_read_byte() -> i64 {
    let mut byte = [0];
    match io::stdin().lock().read_exact(&mut byte) {
        Ok(()) => i64::from(byte[0]),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => -1,
        Err(_) => runtime_exit("stdin read failed"),
    }
}

extern "C" fn sangc_write_byte(value: i64) -> i64 {
    let byte = value as u8;
    io::stdout()
        .lock()
        .write_all(&[byte])
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    i64::from(byte)
}

extern "C" fn print(s: i64) -> i64 {
    let data = unsafe { bytes(s) };
    let mut out = io::stdout().lock();
    out.write_all(data)
        .and_then(|()| out.flush())
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    0
}

extern "C" fn println(s: i64) -> i64 {
    let data = unsafe { bytes(s) };
    let mut out = io::stdout().lock();
    let res = if data.len() < 4096 {
        let mut buf = [0u8; 4096];
        buf[..data.len()].copy_from_slice(data);
        buf[data.len()] = b'\n';
        out.write_all(&buf[..=data.len()])
    } else {
        let mut buf = Vec::with_capacity(data.len() + 1);
        buf.extend_from_slice(data);
        buf.push(b'\n');
        out.write_all(&buf)
    };
    res.and_then(|()| out.flush())
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    0
}

extern "C" fn eprintln(s: i64) -> i64 {
    io::stdout()
        .flush()
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    let data = unsafe { bytes(s) };
    let mut err = io::stderr().lock();
    err.write_all(data)
        .and_then(|()| err.write_all(b"\n"))
        .and_then(|()| err.flush())
        .unwrap_or_else(|_| runtime_exit("stderr write failed"));
    0
}

extern "C" fn exit_program(code: i64) -> i64 {
    if !(0..=255).contains(&code) {
        runtime_exit("exit code out of range");
    }
    io::stdout()
        .flush()
        .unwrap_or_else(|_| runtime_exit("stdout write failed"));
    let _ = io::stderr().flush();
    std::process::exit(code as i32)
}

fn parallel_sum(job: parallel::Job, workers: i64) -> i64 {
    let mut parts = job.parts(workers).unwrap_or_else(|e| runtime_exit(e));
    let Some(first) = parts.next() else { return 0 };
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut sum = 0i64;
        for part in parts {
            match std::thread::Builder::new()
                .stack_size(parallel::STACK_SIZE)
                .spawn_scoped(scope, move || part.run())
            {
                Ok(handle) => handles.push(handle),
                Err(_) => sum = sum.wrapping_add(part.run()),
            }
        }
        sum = sum.wrapping_add(first.run());
        for handle in handles {
            sum = sum.wrapping_add(
                handle
                    .join()
                    .unwrap_or_else(|_| runtime_exit("parallel worker failed")),
            );
        }
        sum
    })
}

extern "C" fn par_sum(
    start: i64,
    end: i64,
    workers: i64,
    reduce: parallel::Reduce,
    fuel: i64,
) -> i64 {
    parallel_sum(parallel::Job::range(start, end, reduce, fuel), workers)
}

extern "C" fn par_sum_by(data: i64, workers: i64, reduce: parallel::Reduce, fuel: i64) -> i64 {
    // SAFETY: MIR verifies this slice borrow. No worker can write to it,
    // and parallel_sum joins every worker before releasing the borrow.
    let job = unsafe { parallel::Job::buffer(data, sangc_v2_rt_buffer_len(data), reduce, fuel) };
    parallel_sum(job, workers)
}

extern "C" fn par_sum_with(
    data: i64,
    start: i64,
    end: i64,
    workers: i64,
    reduce: parallel::Reduce,
    fuel: i64,
) -> i64 {
    // SAFETY: MIR verifies this slice borrow. No worker can write to it,
    // and parallel_sum joins every worker before releasing the borrow.
    let job = unsafe { parallel::Job::range_with(start, end, data, reduce, fuel) };
    parallel_sum(job, workers)
}

extern "C" fn gpu_levenshtein_sum(s: i64, iters: i64) -> i64 {
    let bytes = unsafe { std::ffi::CStr::from_ptr(s as *const std::ffi::c_char).to_bytes() };
    crate::v2::gpu_cuda::gpu_levenshtein_sum(bytes, iters)
        .unwrap_or_else(|e| runtime_exit(&e))
}

/// Same helper the freestanding runtime links, so JIT and native builds
/// decompress through the identical CPUID-dispatched kernel pair.
extern "C" fn sangc_v2_rt_inflate_raw(src: i64, dst: i64) -> i64 {
    buffer::inflate_raw(src, dst)
}

extern "C" fn sangc_arg(index: i64) -> i64 {
    if index < 0 {
        runtime_exit("invalid argument index");
    }
    let index = match usize::try_from(index) {
        Ok(index) => index,
        Err(_) => runtime_exit("invalid argument index"),
    };
    let value = JIT_ARGS.with(|args| args.borrow().get(index + 1).cloned());
    let Some(text) = value else {
        runtime_exit(&format!("missing integer argument {index}"));
    };
    parse_integer_argument(text.to_str().expect("UTF-8 argument"))
        .unwrap_or_else(|| runtime_exit(&format!("invalid integer argument {index}")))
}

impl Backend for JITModule {
    fn cstr_address(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        value: &CString,
    ) -> Result<ir::Value> {
        // Execution borrows the MIR, which owns the NUL-terminated bytes.
        Ok(builder.ins().iconst(types::I64, value.as_ptr() as i64))
    }
}

fn prepare_module(
    externs: &BTreeMap<String, ExternSignature>,
) -> Result<(JITModule, HashMap<String, FuncId>)> {
    let mut flags = settings::builder();
    flags
        .set("opt_level", "speed")
        .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    flags
        .set("is_pic", "false")
        .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    let isa_builder = cranelift_native::builder()
        .map_err(|e| Error::new(format!("host machine is not supported: {e}")))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flags))
        .map_err(|e| Error::new(format!("Cranelift target creation failed: {e}")))?;
    let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
    jit_builder.symbol(RUNTIME_ERROR_SYMBOL, sangc_runtime_error as *const u8);
    jit_builder.symbol(BUFFER_ALLOC_SYMBOL, sangc_v2_rt_buffer_alloc as *const u8);
    jit_builder.symbol(BUFFER_LEN_SYMBOL, sangc_v2_rt_buffer_len as *const u8);
    jit_builder.symbol(BUFFER_LOAD_SYMBOL, sangc_v2_rt_buffer_load as *const u8);
    jit_builder.symbol(BUFFER_STORE_SYMBOL, sangc_v2_rt_buffer_store as *const u8);
    jit_builder.symbol(BUFFER_FREE_SYMBOL, sangc_v2_rt_buffer_free as *const u8);
    jit_builder.symbol(READ_BYTE_SYMBOL, sangc_read_byte as *const u8);
    jit_builder.symbol(WRITE_BYTE_SYMBOL, sangc_write_byte as *const u8);
    jit_builder.symbol(ARG_SYMBOL, sangc_arg as *const u8);
    jit_builder.symbol(EFFECT_PUSH_SYMBOL, sangc_effect_push as *const u8);
    jit_builder.symbol(EFFECT_POP_SYMBOL, sangc_effect_pop as *const u8);
    jit_builder.symbol(EFFECT_FIND_SYMBOL, sangc_effect_find as *const u8);
    jit_builder.symbol(EFFECT_PENDING_SYMBOL, sangc_effect_pending as *const u8);
    jit_builder.symbol(EFFECT_ABORT_SYMBOL, sangc_effect_abort as *const u8);
    jit_builder.symbol(EFFECT_TAKE_SYMBOL, sangc_effect_take as *const u8);
    jit_builder.symbol("sangc_v2_rt_args_len", args_len as *const u8);
    jit_builder.symbol("sangc_v2_rt_arg_at", arg_at as *const u8);
    jit_builder.symbol("sangc_v2_rt_print", print as *const u8);
    jit_builder.symbol("sangc_v2_rt_println", println as *const u8);
    jit_builder.symbol("sangc_v2_rt_eprintln", eprintln as *const u8);
    jit_builder.symbol("sangc_v2_rt_exit", exit_program as *const u8);
    jit_builder.symbol("sangc_v2_rt_push", sangc_v2_rt_push as *const u8);
    jit_builder.symbol("sangc_v2_rt_pop", sangc_v2_rt_pop as *const u8);
    jit_builder.symbol("sangc_v2_rt_clear", sangc_v2_rt_clear as *const u8);
    jit_builder.symbol("sangc_v2_rt_buffer_alloc_u8", sangc_v2_rt_buffer_alloc_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_buffer_load_u8", sangc_v2_rt_buffer_load_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_buffer_store_u8", sangc_v2_rt_buffer_store_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_buffer_free_u8", sangc_v2_rt_buffer_free_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_push_u8", sangc_v2_rt_push_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_pop_u8", sangc_v2_rt_pop_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_clear_u8", sangc_v2_rt_clear_u8 as *const u8);
    jit_builder.symbol("sangc_v2_rt_subslice", sangc_v2_rt_subslice as *const u8);
    jit_builder.symbol("sangc_v2_rt_par_sum", par_sum as *const u8);
    jit_builder.symbol("sangc_v2_rt_par_sum_by", par_sum_by as *const u8);
    jit_builder.symbol("sangc_v2_rt_par_sum_with", par_sum_with as *const u8);
    jit_builder.symbol("sangc_v2_rt_gpu_levenshtein_sum", gpu_levenshtein_sum as *const u8);
    jit_builder.symbol(
        "sangc_v2_rt_inflate_raw",
        sangc_v2_rt_inflate_raw as *const u8,
    );
    jit_builder.symbol("sangc_v2_rt_str_count_byte", str_count_byte as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_mark", str_mark as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_keep", str_keep as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_reset", str_reset as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_len", str_len as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_byte_at", str_byte_at as *const u8);
    jit_builder.symbol("sangc_v2_rt_int_to_str", int_to_str as *const u8);
    jit_builder.symbol("sangc_v2_rt_parse_int", parse_int as *const u8);
    jit_builder.symbol(
        "sangc_v2_rt_str_starts_with",
        string_search::sangc_v2_rt_str_starts_with as *const u8,
    );
    jit_builder.symbol(
        "sangc_v2_rt_str_ends_with",
        string_search::sangc_v2_rt_str_ends_with as *const u8,
    );
    jit_builder.symbol(
        "sangc_v2_rt_str_find",
        string_search::sangc_v2_rt_str_find as *const u8,
    );
    jit_builder.symbol("sangc_v2_rt_str_eq", str_eq as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_concat", str_concat as *const u8);
    jit_builder.symbol("sangc_v2_rt_str_slice", str_slice as *const u8);
    jit_builder.symbol("sangc_v2_rt_read_file", read_file as *const u8);
    jit_builder.symbol("sangc_v2_rt_read_line", read_line as *const u8);
    jit_builder.symbol("sangc_v2_rt_write_file", write_file as *const u8);
    let mut module = JITModule::new(jit_builder);

    let mut ids = HashMap::new();
    cranelift_backend::declare_runtime(&mut module, &mut ids)?;
    // An unresolved Import panics during relocation. Preemptible uses the
    // same process lookup but lets us diagnose a missing symbol first.
    cranelift_backend::declare_externs(&mut module, externs, &mut ids, Linkage::Preemptible)?;
    for name in externs.keys() {
        if module.get_address(&ids[name].into()).is_null() {
            return Err(Error::new(format!("unresolved extern C symbol {name}")));
        }
    }
    Ok((module, ids))
}

fn compile(program: &MirProgram) -> Result<(JITModule, Option<FuncId>)> {
    let (mut module, mut ids) = prepare_module(&program.externs)?;
    let signatures = cranelift_backend::declare_program(&mut module, program, &mut ids, |name| {
        (name.to_owned(), Linkage::Local)
    })?;
    cranelift_backend::compile_program(&mut module, program, &ids, &signatures)?;
    module
        .finalize_definitions()
        .map_err(|e| Error::new(format!("Cranelift linking failed: {e}")))?;
    Ok((module, ids.get("main").copied()))
}

/// Validate the complete Cranelift SSA/codegen path without executing `main`.
pub fn compile_check(program: &MirProgram) -> Result<()> {
    compile(program).map(|_| ())
}

/// Validate imports without compiling or executing any Sang function.
pub fn check_externs(program: &HirProgram) -> Result<()> {
    check_imports(&program.required_externs())
}

/// Native builds use the same symbol lookup as the JIT, before linking.
pub(super) fn check_imports(externs: &BTreeMap<String, ExternSignature>) -> Result<()> {
    if !externs.is_empty() {
        prepare_module(externs)?;
    }
    Ok(())
}

/// Compile all functions to native code with Cranelift and execute `main`.
pub fn execute(program: &MirProgram) -> Result<i64> {
    execute_with_args(program, &[])
}

/// Embedded programs use "sang" as their program name.
pub fn execute_with_args(program: &MirProgram, args: &[String]) -> Result<i64> {
    execute_named(program, "sang", args)
}

pub(super) fn execute_named(program: &MirProgram, name: &str, args: &[String]) -> Result<i64> {
    let (module, main) = compile(program)?;
    let main = main.ok_or_else(|| Error::new("missing fn main"))?;
    let ptr = module.get_finalized_function(main);
    // SAFETY: `main` was compiled in this module with one hidden i64 fuel
    // parameter and one i64 return using the target's default C-compatible
    // calling convention. The module outlives the call, so the executable
    // code pointer is valid.
    let main_fn = unsafe { std::mem::transmute::<*const u8, extern "C" fn(i64) -> i64>(ptr) };
    let argv = std::iter::once(name)
        .chain(args.iter().map(String::as_str))
        .map(|s| CString::new(s).map_err(|_| Error::new("argument contains NUL")))
        .collect::<Result<Vec<_>>>()?;
    JIT_ARGS.with(|stored| *stored.borrow_mut() = argv);
    let result = main_fn(CALL_STACK_BUDGET_BYTES);
    JIT_ARGS.with(|args| args.borrow_mut().clear());
    STRINGS.with(|arena| arena.borrow_mut().clear());
    Ok(result)
}
