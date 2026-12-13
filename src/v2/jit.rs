use super::error::{Error, Result};
use super::hir::{CType, HirProgram, Structs, Type};
use super::mir::{MirFunction, MirInst, MirProgram, Terminator, ValueId};
use super::syntax::{BinOp, UnaryOp};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, UserFuncName};
use cranelift_codegen::settings::Configurable;
use cranelift_codegen::{ir, settings};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, Read, Write};

const RUNTIME_ERROR_SYMBOL: &str = "$sangc_runtime_error";
const BUFFER_ALLOC_SYMBOL: &str = "$sangc_buffer_alloc";
const BUFFER_LEN_SYMBOL: &str = "$sangc_buffer_len";
const BUFFER_LOAD_SYMBOL: &str = "$sangc_buffer_load";
const BUFFER_STORE_SYMBOL: &str = "$sangc_buffer_store";
const BUFFER_FREE_SYMBOL: &str = "$sangc_buffer_free";
const READ_BYTE_SYMBOL: &str = "$sangc_read_byte";
const WRITE_BYTE_SYMBOL: &str = "$sangc_write_byte";
const ARG_SYMBOL: &str = "$sangc_arg";
const RUNTIME_ERROR_CALL_DEPTH: i64 = 3;
const CALL_STACK_BUDGET_BYTES: i64 = 2 * 1024 * 1024;
const FRAME_BASE_BYTES: i64 = 256;
const FRAME_BYTES_PER_SLOT: i64 = 8;

thread_local! {
    static JIT_ARGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

extern "C" fn sangc_runtime_error(code: i64) {
    match code {
        1 => eprintln!("sang runtime error: division by zero"),
        2 => eprintln!("sang runtime error: integer division overflow"),
        RUNTIME_ERROR_CALL_DEPTH => eprintln!("sang runtime error: maximum call depth exceeded"),
        _ => eprintln!("sang runtime error: unknown runtime error {code}"),
    }
    std::process::exit(1);
}

fn runtime_exit(message: &str) -> ! {
    eprintln!("sang runtime error: {message}");
    std::process::exit(1)
}

fn buffer_layout(len: i64) -> std::result::Result<Layout, &'static str> {
    if len < 0 {
        return Err("invalid buffer size");
    }
    let len = usize::try_from(len).map_err(|_| "invalid buffer size")?;
    let slots = len.checked_add(1).ok_or("invalid buffer size")?;
    let size = slots
        .checked_mul(std::mem::size_of::<i64>())
        .ok_or("invalid buffer size")?;
    Layout::from_size_align(size, std::mem::align_of::<i64>()).map_err(|_| "invalid buffer size")
}

unsafe fn buffer_data(buffer: *mut i64) -> *mut i64 {
    // SAFETY: The allocation layout reserves one i64 length header followed by
    // the element payload, so adding one element size lands in the payload.
    unsafe { buffer.add(1) }
}

extern "C" fn sangc_buffer_alloc(len: i64, fill: i64) -> i64 {
    let layout = buffer_layout(len).unwrap_or_else(|message| runtime_exit(message));
    // SAFETY: `layout` is nonzero-sized and valid. Null is checked before the
    // pointer is written, used, or returned.
    let raw = unsafe { alloc_zeroed(layout) } as *mut i64;
    if raw.is_null() {
        runtime_exit("buffer allocation failed");
    }
    // SAFETY: `raw` points to the initialized header and payload described by
    // `buffer_layout`; writes below stay inside that allocation.
    unsafe {
        raw.write(len);
        if fill != 0 {
            let data = buffer_data(raw);
            for index in 0..len {
                data.add(usize::try_from(index).unwrap_or(0)).write(fill);
            }
        }
    }
    raw as i64
}

extern "C" fn sangc_buffer_len(buffer: i64) -> i64 {
    if buffer == 0 {
        runtime_exit("null buffer");
    }
    // SAFETY: non-null buffer pointers in generated programs originate from
    // `sangc_buffer_alloc` and remain live until their owning scope ends.
    unsafe { (buffer as *const i64).read() }
}

fn checked_index(buffer: i64, index: i64) -> usize {
    let len = sangc_buffer_len(buffer);
    if index < 0 || index >= len {
        runtime_exit("index out of bounds");
    }
    usize::try_from(index).unwrap_or_else(|_| runtime_exit("index out of bounds"))
}

extern "C" fn sangc_buffer_load(buffer: i64, index: i64) -> i64 {
    let index = checked_index(buffer, index);
    // SAFETY: `checked_index` proves the payload element is in bounds and the
    // owner is live for the duration of this call.
    unsafe { buffer_data(buffer as *mut i64).add(index).read() }
}

extern "C" fn sangc_buffer_store(buffer: i64, index: i64, value: i64) {
    let index = checked_index(buffer, index);
    // SAFETY: `checked_index` proves the payload element is in bounds and the
    // owner is live for the duration of this call.
    unsafe {
        buffer_data(buffer as *mut i64).add(index).write(value);
    }
}

extern "C" fn sangc_buffer_free(buffer: i64) {
    if buffer == 0 {
        runtime_exit("null buffer");
    }
    let ptr = buffer as *mut i64;
    // SAFETY: freeing is emitted once at the end of the owning lexical scope;
    // slices passed to callees never own or free the allocation.
    unsafe {
        let len = ptr.read();
        let layout = buffer_layout(len).unwrap_or_else(|message| runtime_exit(message));
        dealloc(ptr as *mut u8, layout);
    }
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

extern "C" fn sangc_arg(index: i64) -> i64 {
    if index < 0 {
        runtime_exit("invalid argument index");
    }
    let index = match usize::try_from(index) {
        Ok(index) => index,
        Err(_) => runtime_exit("invalid argument index"),
    };
    let value = JIT_ARGS.with(|args| args.borrow().get(index).cloned());
    let Some(text) = value else {
        runtime_exit(&format!("missing integer argument {index}"));
    };
    parse_integer_argument(&text)
        .unwrap_or_else(|| runtime_exit(&format!("invalid integer argument {index}")))
}

fn cl_type(ty: Type) -> ir::Type {
    match ty {
        Type::Struct(_)
        | Type::Enum(_)
        | Type::I64
        | Type::Buffer
        | Type::Slice
        | Type::Unit
        | Type::CStr => types::I64,
        Type::Bool => types::I8,
    }
}

fn signature(module: &JITModule, function: &MirFunction) -> ir::Signature {
    let mut sig = module.make_signature();
    for ty in &function.params {
        sig.params.push(AbiParam::new(cl_type(*ty)));
    }
    sig.params.push(AbiParam::new(types::I64));
    if function.return_type.is_aggregate() {
        // The caller owns the result slot. No address into a callee frame escapes.
        sig.params.push(AbiParam::new(types::I64));
    } else {
        sig.returns
            .push(AbiParam::new(cl_type(function.return_type)));
    }
    sig
}

fn frame_cost(function: &MirFunction, structs: &Structs) -> i64 {
    let max_outgoing_args = function
        .blocks
        .iter()
        .flat_map(|block| block.instructions.iter())
        .map(|inst| match inst {
            MirInst::Call { args, dst, .. } => {
                args.len() + 1 + usize::from(function.values[*dst].is_aggregate())
            }
            _ => 0,
        })
        .max()
        .unwrap_or(0);
    let slots = function
        .values
        .iter()
        .chain(&function.locals)
        .map(|&ty| structs.words(ty))
        .sum::<usize>()
        .saturating_add(max_outgoing_args)
        .saturating_add(1);
    FRAME_BASE_BYTES.saturating_add(
        i64::try_from(slots)
            .unwrap_or(i64::MAX / FRAME_BYTES_PER_SLOT)
            .saturating_mul(FRAME_BYTES_PER_SLOT),
    )
}

fn runtime_ref(
    module: &mut JITModule,
    builder: &mut FunctionBuilder<'_>,
    ids: &HashMap<String, FuncId>,
    symbol: &str,
) -> Result<ir::FuncRef> {
    let id = ids
        .get(symbol)
        .copied()
        .ok_or_else(|| Error::new(format!("internal missing runtime import {symbol}")))?;
    Ok(module.declare_func_in_func(id, builder.func))
}

fn aggregate_slot(builder: &mut FunctionBuilder<'_>, words: usize) -> ir::Value {
    let slot = builder.create_sized_stack_slot(ir::StackSlotData::new(
        ir::StackSlotKind::ExplicitSlot,
        (words * 8) as u32,
        3,
    ));
    builder.ins().stack_addr(types::I64, slot, 0)
}

// Aggregate SSA values point at immutable snapshots. Mutable locals and return
// destinations have independent storage, including across loop backedges.
fn store_value(
    module: &JITModule,
    builder: &mut FunctionBuilder<'_>,
    structs: &Structs,
    ty: Type,
    dest: ir::Value,
    value: ir::Value,
) {
    let flags = ir::MemFlagsData::new();
    if ty.is_aggregate() {
        builder.emit_small_memory_copy(
            module.target_config(),
            dest,
            value,
            (structs.words(ty) * 8) as u64,
            8,
            8,
            false,
            flags,
        );
    } else {
        let word = if ty == Type::Bool {
            builder.ins().uextend(types::I64, value)
        } else {
            value
        };
        builder.ins().store(flags, word, dest, 0);
    }
}

fn compile_function(
    module: &mut JITModule,
    function: &MirFunction,
    program: &MirProgram,
    func_id: FuncId,
    ids: &HashMap<String, FuncId>,
    sig: ir::Signature,
) -> Result<()> {
    let structs = &program.structs;
    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, func_id.as_u32());
    let mut func_ctx = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);
        let prologue = builder.create_block();
        let depth_error = builder.create_block();
        let mut blocks = Vec::new();
        for _ in &function.blocks {
            blocks.push(builder.create_block());
        }
        builder.set_cold_block(depth_error);
        let mut locals = Vec::new();
        for ty in &function.locals {
            locals.push(builder.declare_var(cl_type(*ty)));
        }
        let mut prologue_args = Vec::new();
        for ty in &function.params {
            prologue_args.push(builder.append_block_param(prologue, cl_type(*ty)));
        }
        let prologue_fuel = builder.append_block_param(prologue, types::I64);
        let result_ptr = function
            .return_type
            .is_aggregate()
            .then(|| builder.append_block_param(prologue, types::I64));
        let mut values: HashMap<ValueId, ir::Value> = HashMap::new();
        for (block_index, mir_block) in function.blocks.iter().enumerate() {
            for param in &mir_block.params {
                let ty = function
                    .values
                    .get(*param)
                    .copied()
                    .ok_or_else(|| Error::new("internal unknown MIR value type"))?;
                let value = builder.append_block_param(blocks[block_index], cl_type(ty));
                values.insert(*param, value);
            }
        }
        let fuel = builder.append_block_param(
            blocks
                .first()
                .copied()
                .ok_or_else(|| Error::new("internal function without entry block"))?,
            types::I64,
        );

        builder.switch_to_block(prologue);
        for (&variable, &ty) in locals.iter().zip(&function.locals) {
            if ty.is_aggregate() {
                let slot = aggregate_slot(&mut builder, structs.words(ty));
                builder.def_var(variable, slot);
            }
        }
        let cost = builder
            .ins()
            .iconst(types::I64, frame_cost(function, structs));
        let insufficient = builder
            .ins()
            .icmp(IntCC::SignedLessThan, prologue_fuel, cost);
        let remaining_fuel = builder.ins().isub(prologue_fuel, cost);
        let mut entry_args: Vec<ir::BlockArg> = prologue_args
            .iter()
            .copied()
            .map(ir::BlockArg::from)
            .collect();
        entry_args.push(remaining_fuel.into());
        builder
            .ins()
            .brif(insufficient, depth_error, &[], blocks[0], &entry_args);

        builder.switch_to_block(depth_error);
        let runtime = runtime_ref(module, &mut builder, ids, RUNTIME_ERROR_SYMBOL)?;
        let code = builder.ins().iconst(types::I64, RUNTIME_ERROR_CALL_DEPTH);
        builder.ins().call(runtime, &[code]);
        builder.ins().trap(ir::TrapCode::unwrap_user(1));

        for (block_index, mir_block) in function.blocks.iter().enumerate() {
            builder.switch_to_block(blocks[block_index]);
            for inst in &mir_block.instructions {
                match inst {
                    MirInst::Struct { dst, fields } | MirInst::Variant { dst, fields, .. } => {
                        let words = structs.words(function.values[*dst]);
                        let slot = aggregate_slot(&mut builder, words);
                        if let MirInst::Variant { tag, .. } = inst {
                            let tag = builder.ins().iconst(types::I64, *tag as i64);
                            builder.ins().store(ir::MemFlagsData::new(), tag, slot, 0);
                            // Whole-value copies also cover the inactive payload suffix.
                            let used = fields.last().map_or(1, |&(offset, id)| {
                                offset + structs.words(function.values[id])
                            });
                            if used < words {
                                let padding = builder.ins().iadd_imm_s(slot, (used * 8) as i64);
                                builder.emit_small_memset(
                                    module.target_config(),
                                    padding,
                                    0,
                                    ((words - used) * 8) as u64,
                                    8,
                                    ir::MemFlagsData::new(),
                                );
                            }
                        } else if fields.is_empty() {
                            let zero = builder.ins().iconst(types::I64, 0);
                            builder.ins().store(ir::MemFlagsData::new(), zero, slot, 0);
                        }
                        for &(offset, value) in fields {
                            let dest = builder.ins().iadd_imm_s(slot, (offset * 8) as i64);
                            store_value(
                                module,
                                &mut builder,
                                structs,
                                function.values[value],
                                dest,
                                values[&value],
                            );
                        }
                        values.insert(*dst, slot);
                    }
                    MirInst::Tag { dst, base } => {
                        let tag = builder.ins().load(
                            types::I64,
                            ir::MemFlagsData::new(),
                            values[base],
                            0,
                        );
                        values.insert(*dst, tag);
                    }
                    MirInst::Payload {
                        dst, base, offset, ..
                    }
                    | MirInst::FieldGet { dst, base, offset } => {
                        let address = builder.ins().iadd_imm_s(values[base], (offset * 8) as i64);
                        let ty = function.values[*dst];
                        let value = if ty.is_aggregate() {
                            address
                        } else {
                            let word =
                                builder
                                    .ins()
                                    .load(types::I64, ir::MemFlagsData::new(), address, 0);
                            if ty == Type::Bool {
                                builder.ins().ireduce(types::I8, word)
                            } else {
                                word
                            }
                        };
                        values.insert(*dst, value);
                    }
                    MirInst::FieldSet {
                        local,
                        offsets,
                        value,
                    } => {
                        let base = builder.use_var(locals[*local]);
                        let dest = builder
                            .ins()
                            .iadd_imm_s(base, (offsets.iter().sum::<usize>() * 8) as i64);
                        store_value(
                            module,
                            &mut builder,
                            structs,
                            function.values[*value],
                            dest,
                            values[value],
                        );
                    }
                    MirInst::CStr { dst, value } => {
                        // Execution borrows the MIR, which owns the NUL-terminated bytes.
                        let address = value.as_ptr() as i64;
                        values.insert(*dst, builder.ins().iconst(types::I64, address));
                    }
                    MirInst::Const { dst, value } => {
                        let v = builder.ins().iconst(cl_type(function.values[*dst]), *value);
                        values.insert(*dst, v);
                    }
                    MirInst::Unary { dst, op, value } => {
                        let input = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let v = match op {
                            UnaryOp::Neg => builder.ins().ineg(input),
                        };
                        values.insert(*dst, v);
                    }
                    MirInst::Binary {
                        dst,
                        op,
                        left,
                        right,
                    } => {
                        let a = values
                            .get(left)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let b = values
                            .get(right)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let v = match op {
                            BinOp::Add => builder.ins().iadd(a, b),
                            BinOp::Sub => builder.ins().isub(a, b),
                            BinOp::Mul => builder.ins().imul(a, b),
                            BinOp::Div => builder.ins().sdiv(a, b),
                            BinOp::Rem => builder.ins().srem(a, b),
                            BinOp::Eq => builder.ins().icmp(IntCC::Equal, a, b),
                            BinOp::Ne => builder.ins().icmp(IntCC::NotEqual, a, b),
                            BinOp::Lt => builder.ins().icmp(IntCC::SignedLessThan, a, b),
                            BinOp::Le => builder.ins().icmp(IntCC::SignedLessThanOrEqual, a, b),
                            BinOp::Gt => builder.ins().icmp(IntCC::SignedGreaterThan, a, b),
                            BinOp::Ge => builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                        };
                        values.insert(*dst, v);
                    }
                    MirInst::Call {
                        dst,
                        function: callee,
                        args,
                    } => {
                        let callee_id = ids
                            .get(callee)
                            .copied()
                            .ok_or_else(|| Error::new("internal unknown MIR callee"))?;
                        let local_callee = module.declare_func_in_func(callee_id, builder.func);
                        let mut call_args = Vec::new();
                        for arg in args {
                            call_args.push(
                                values
                                    .get(arg)
                                    .copied()
                                    .ok_or_else(|| Error::new("internal unresolved MIR value"))?,
                            );
                        }
                        if let Some(external) = program.externs.get(callee) {
                            if module.get_address(&callee_id.into()).is_null() {
                                return Err(Error::new(format!(
                                    "unresolved extern C symbol {callee}"
                                )));
                            }
                            for (arg, ty) in call_args.iter_mut().zip(&external.params) {
                                if *ty == CType::I32 {
                                    *arg = builder.ins().ireduce(types::I32, *arg);
                                }
                            }
                            let call = builder.ins().call(local_callee, &call_args);
                            let mut result = builder.inst_results(call)[0];
                            if external.result == CType::I32 {
                                result = builder.ins().sextend(types::I64, result);
                            }
                            values.insert(*dst, result);
                            continue;
                        }
                        call_args.push(fuel);
                        let ty = function.values[*dst];
                        let result = if ty.is_aggregate() {
                            let slot = aggregate_slot(&mut builder, structs.words(ty));
                            call_args.push(slot);
                            builder.ins().call(local_callee, &call_args);
                            slot
                        } else {
                            let call = builder.ins().call(local_callee, &call_args);
                            builder.inst_results(call)[0]
                        };
                        values.insert(*dst, result);
                    }
                    MirInst::LocalGet { dst, local } => {
                        let variable = locals
                            .get(*local)
                            .copied()
                            .ok_or_else(|| Error::new("internal invalid MIR local"))?;
                        let value = builder.use_var(variable);
                        let ty = function.values[*dst];
                        let snapshot = if ty.is_aggregate() {
                            let slot = aggregate_slot(&mut builder, structs.words(ty));
                            store_value(module, &mut builder, structs, ty, slot, value);
                            slot
                        } else {
                            value
                        };
                        values.insert(*dst, snapshot);
                    }
                    MirInst::LocalSet { local, value } => {
                        let variable = locals
                            .get(*local)
                            .copied()
                            .ok_or_else(|| Error::new("internal invalid MIR local"))?;
                        let value = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let ty = function.locals[*local];
                        if ty.is_aggregate() {
                            let slot = builder.use_var(variable);
                            store_value(module, &mut builder, structs, ty, slot, value);
                        } else {
                            builder.def_var(variable, value);
                        }
                    }
                    MirInst::BufferAlloc { dst, len, fill } => {
                        let len = values
                            .get(len)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let fill = values
                            .get(fill)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, BUFFER_ALLOC_SYMBOL)?;
                        let call = builder.ins().call(callee, &[len, fill]);
                        let result =
                            builder.inst_results(call).first().copied().ok_or_else(|| {
                                Error::new("internal buffer allocation without result")
                            })?;
                        values.insert(*dst, result);
                    }
                    MirInst::BufferLen { dst, buffer } => {
                        let buffer = values
                            .get(buffer)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, BUFFER_LEN_SYMBOL)?;
                        let call = builder.ins().call(callee, &[buffer]);
                        let result = builder
                            .inst_results(call)
                            .first()
                            .copied()
                            .ok_or_else(|| Error::new("internal len without result"))?;
                        values.insert(*dst, result);
                    }
                    MirInst::BufferLoad { dst, buffer, index } => {
                        let buffer = values
                            .get(buffer)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let index = values
                            .get(index)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, BUFFER_LOAD_SYMBOL)?;
                        let call = builder.ins().call(callee, &[buffer, index]);
                        let result = builder
                            .inst_results(call)
                            .first()
                            .copied()
                            .ok_or_else(|| Error::new("internal load without result"))?;
                        values.insert(*dst, result);
                    }
                    MirInst::BufferStore {
                        buffer,
                        index,
                        value,
                    } => {
                        let buffer = values
                            .get(buffer)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let index = values
                            .get(index)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let value = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, BUFFER_STORE_SYMBOL)?;
                        builder.ins().call(callee, &[buffer, index, value]);
                    }
                    MirInst::BufferFree { buffer } => {
                        let buffer = values
                            .get(buffer)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, BUFFER_FREE_SYMBOL)?;
                        builder.ins().call(callee, &[buffer]);
                    }
                    MirInst::ReadByte { dst } => {
                        let callee = runtime_ref(module, &mut builder, ids, READ_BYTE_SYMBOL)?;
                        let call = builder.ins().call(callee, &[]);
                        values.insert(*dst, builder.inst_results(call)[0]);
                    }
                    MirInst::WriteByte { dst, byte } => {
                        let byte = *values
                            .get(byte)
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, WRITE_BYTE_SYMBOL)?;
                        let call = builder.ins().call(callee, &[byte]);
                        values.insert(*dst, builder.inst_results(call)[0]);
                    }
                    MirInst::Arg { dst, index } => {
                        let index = values
                            .get(index)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let callee = runtime_ref(module, &mut builder, ids, ARG_SYMBOL)?;
                        let call = builder.ins().call(callee, &[index]);
                        let result = builder
                            .inst_results(call)
                            .first()
                            .copied()
                            .ok_or_else(|| Error::new("internal arg without result"))?;
                        values.insert(*dst, result);
                    }
                }
            }
            match mir_block
                .terminator
                .as_ref()
                .ok_or_else(|| Error::new("internal MIR block without terminator"))?
            {
                Terminator::Jump { target, args } => {
                    let mut jump_args = Vec::new();
                    for arg in args {
                        jump_args.push(
                            values
                                .get(arg)
                                .copied()
                                .ok_or_else(|| Error::new("internal unresolved MIR value"))?
                                .into(),
                        );
                    }
                    let target = blocks
                        .get(*target)
                        .copied()
                        .ok_or_else(|| Error::new("internal invalid MIR jump"))?;
                    builder.ins().jump(target, &jump_args);
                }
                Terminator::Branch {
                    condition,
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                } => {
                    let condition = values
                        .get(condition)
                        .copied()
                        .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                    let convert = |args: &[ValueId]| -> Result<Vec<ir::BlockArg>> {
                        args.iter()
                            .map(|arg| {
                                values
                                    .get(arg)
                                    .copied()
                                    .map(Into::into)
                                    .ok_or_else(|| Error::new("internal unresolved MIR value"))
                            })
                            .collect()
                    };
                    let then_args = convert(then_args)?;
                    let else_args = convert(else_args)?;
                    let then_target = blocks
                        .get(*then_target)
                        .copied()
                        .ok_or_else(|| Error::new("internal invalid MIR branch"))?;
                    let else_target = blocks
                        .get(*else_target)
                        .copied()
                        .ok_or_else(|| Error::new("internal invalid MIR branch"))?;
                    builder
                        .ins()
                        .brif(condition, then_target, &then_args, else_target, &else_args);
                }
                Terminator::RuntimeError { code } => {
                    let runtime = runtime_ref(module, &mut builder, ids, RUNTIME_ERROR_SYMBOL)?;
                    let code = builder.ins().iconst(types::I64, *code);
                    builder.ins().call(runtime, &[code]);
                    builder.ins().trap(ir::TrapCode::unwrap_user(1));
                }
                Terminator::Return { value } => {
                    let value = values
                        .get(value)
                        .copied()
                        .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                    if let Some(dest) = result_ptr {
                        store_value(
                            module,
                            &mut builder,
                            structs,
                            function.return_type,
                            dest,
                            value,
                        );
                        builder.ins().return_(&[]);
                    } else {
                        builder.ins().return_(&[value]);
                    }
                }
            }
        }
        builder.seal_all_blocks();
        builder.finalize(module.target_config());
    }
    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| Error::new(format!("Cranelift definition failed: {e}")))?;
    module.clear_context(&mut ctx);
    Ok(())
}

fn declare_runtime(module: &mut JITModule, ids: &mut HashMap<String, FuncId>) -> Result<()> {
    let mut declare = |symbol: &str, params: usize, returns: bool| -> Result<()> {
        let mut sig = module.make_signature();
        for _ in 0..params {
            sig.params.push(AbiParam::new(types::I64));
        }
        if returns {
            sig.returns.push(AbiParam::new(types::I64));
        }
        let id = module
            .declare_function(symbol, Linkage::Import, &sig)
            .map_err(|e| Error::new(format!("Cranelift runtime declaration failed: {e}")))?;
        ids.insert(symbol.to_owned(), id);
        Ok(())
    };
    declare(RUNTIME_ERROR_SYMBOL, 1, false)?;
    declare(BUFFER_ALLOC_SYMBOL, 2, true)?;
    declare(BUFFER_LEN_SYMBOL, 1, true)?;
    declare(BUFFER_LOAD_SYMBOL, 2, true)?;
    declare(BUFFER_STORE_SYMBOL, 3, false)?;
    declare(BUFFER_FREE_SYMBOL, 1, false)?;
    declare(READ_BYTE_SYMBOL, 0, true)?;
    declare(WRITE_BYTE_SYMBOL, 1, true)?;
    declare(ARG_SYMBOL, 1, true)?;
    Ok(())
}

fn compile(program: &MirProgram) -> Result<(JITModule, FuncId)> {
    let mut flags = settings::builder();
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
    jit_builder.symbol(BUFFER_ALLOC_SYMBOL, sangc_buffer_alloc as *const u8);
    jit_builder.symbol(BUFFER_LEN_SYMBOL, sangc_buffer_len as *const u8);
    jit_builder.symbol(BUFFER_LOAD_SYMBOL, sangc_buffer_load as *const u8);
    jit_builder.symbol(BUFFER_STORE_SYMBOL, sangc_buffer_store as *const u8);
    jit_builder.symbol(BUFFER_FREE_SYMBOL, sangc_buffer_free as *const u8);
    jit_builder.symbol(READ_BYTE_SYMBOL, sangc_read_byte as *const u8);
    jit_builder.symbol(WRITE_BYTE_SYMBOL, sangc_write_byte as *const u8);
    jit_builder.symbol(ARG_SYMBOL, sangc_arg as *const u8);
    let mut module = JITModule::new(jit_builder);

    let mut ids = HashMap::new();
    let mut signatures = HashMap::new();
    declare_runtime(&mut module, &mut ids)?;
    for (name, external) in &program.externs {
        let abi_param = |ty: CType| match ty {
            CType::I32 => AbiParam::new(types::I32).sext(),
            CType::I64 | CType::CStr => AbiParam::new(types::I64),
        };
        let mut sig = module.make_signature();
        sig.params
            .extend(external.params.iter().copied().map(abi_param));
        sig.returns.push(abi_param(external.result));
        // An unresolved Import panics during relocation. Preemptible uses the
        // same process lookup but lets us diagnose a missing symbol first.
        let id = module
            .declare_function(name, Linkage::Preemptible, &sig)
            .map_err(|e| Error::new(format!("Cranelift extern declaration failed: {e}")))?;
        ids.insert(name.clone(), id);
    }
    for function in &program.functions {
        let sig = signature(&module, function);
        let id = module
            .declare_function(&function.name, Linkage::Local, &sig)
            .map_err(|e| Error::new(format!("Cranelift declaration failed: {e}")))?;
        ids.insert(function.name.clone(), id);
        signatures.insert(function.name.clone(), sig);
    }
    for function in &program.functions {
        let id = ids
            .get(&function.name)
            .copied()
            .ok_or_else(|| Error::new("internal missing function declaration"))?;
        let sig = signatures
            .get(&function.name)
            .cloned()
            .ok_or_else(|| Error::new("internal missing function signature"))?;
        compile_function(&mut module, function, program, id, &ids, sig)?;
    }
    module
        .finalize_definitions()
        .map_err(|e| Error::new(format!("Cranelift linking failed: {e}")))?;
    let main = ids
        .get("main")
        .copied()
        .ok_or_else(|| Error::new("missing fn main"))?;
    Ok((module, main))
}

/// Validate the complete Cranelift SSA/codegen path without executing `main`.
pub fn compile_check(program: &MirProgram) -> Result<()> {
    compile(program).map(|_| ())
}

/// Resolve every extern symbol the program calls, whether or not `main` can
/// reach the caller. Both backends bind these names in this process, so one
/// lookup keeps `check`, `run` and `build` in agreement instead of letting the
/// C optimizer drop an unreachable caller and hide a missing symbol.
pub fn check_externs(program: &HirProgram) -> Result<()> {
    for name in program.called_externs() {
        if !symbol_is_resolvable(name) {
            return Err(Error::new(format!("unresolved extern C symbol {name}")));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn symbol_is_resolvable(name: &str) -> bool {
    use std::ffi::{c_char, c_void, CString};
    // glibc and musl spell the default handle as a null pointer; Darwin uses -2.
    #[cfg(target_os = "macos")]
    let handle = -2isize as *mut c_void;
    #[cfg(not(target_os = "macos"))]
    let handle = std::ptr::null_mut();
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let Ok(name) = CString::new(name) else {
        return false;
    };
    // SAFETY: `handle` is the platform default handle and `name` is a live
    // NUL-terminated string; dlsym only reads both.
    !unsafe { dlsym(handle, name.as_ptr()) }.is_null()
}

/// Non-unix hosts expose no process symbol table; the platform linker decides.
#[cfg(not(unix))]
fn symbol_is_resolvable(_name: &str) -> bool {
    true
}

/// Compile all functions to native code with Cranelift and execute `main`.
pub fn execute(program: &MirProgram) -> Result<i64> {
    let (module, main) = compile(program)?;
    let ptr = module.get_finalized_function(main);
    // SAFETY: `main` was compiled in this module with one hidden i64 fuel
    // parameter and one i64 return using the target's default C-compatible
    // calling convention. The module outlives the call, so the executable
    // code pointer is valid.
    let main_fn = unsafe { std::mem::transmute::<*const u8, extern "C" fn(i64) -> i64>(ptr) };
    Ok(main_fn(CALL_STACK_BUDGET_BYTES))
}

/// Execute with process-style integer argument strings available to `arg(n)`.
pub fn execute_with_args(program: &MirProgram, args: &[String]) -> Result<i64> {
    JIT_ARGS.with(|stored| *stored.borrow_mut() = args.to_vec());
    let result = execute(program);
    JIT_ARGS.with(|stored| stored.borrow_mut().clear());
    result
}
