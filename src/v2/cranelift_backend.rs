use super::error::{Error, Result};
use super::hir::{
    CType, ExternSignature, Structs, Type, FRAME_CAPTURE_BASE, FRAME_EFFECT_WORD, FRAME_SITE_WORD,
    FRAME_TAG_WORD, FRAME_VALUE_WORD,
};
use super::mir::{MirFunction, MirInst, MirProgram, Terminator, ValueId};
use super::syntax::{BinOp, UnaryOp};
use cranelift_codegen::ir;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, UserFuncName};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;

mod buffer_access;
mod invariant_div;
mod numeric;

pub const RUNTIME_ERROR_SYMBOL: &str = "sangc_v2_rt_error";
pub const BUFFER_ALLOC_SYMBOL: &str = "sangc_v2_rt_buffer_alloc";
pub const BUFFER_LEN_SYMBOL: &str = "sangc_v2_rt_buffer_len";
pub const BUFFER_LOAD_SYMBOL: &str = "sangc_v2_rt_buffer_load";
pub const BUFFER_STORE_SYMBOL: &str = "sangc_v2_rt_buffer_store";
pub const BUFFER_FREE_SYMBOL: &str = "sangc_v2_rt_buffer_free";
pub const READ_BYTE_SYMBOL: &str = "sangc_v2_rt_read_byte";
pub const WRITE_BYTE_SYMBOL: &str = "sangc_v2_rt_write_byte";
pub const ARG_SYMBOL: &str = "sangc_v2_rt_arg";
pub const EFFECT_PUSH_SYMBOL: &str = "sangc_v2_rt_effect_push";
pub const EFFECT_POP_SYMBOL: &str = "sangc_v2_rt_effect_pop";
pub const EFFECT_FIND_SYMBOL: &str = "sangc_v2_rt_effect_find";
pub const EFFECT_PENDING_SYMBOL: &str = "sangc_v2_rt_effect_pending";
pub const EFFECT_ABORT_SYMBOL: &str = "sangc_v2_rt_effect_abort";
pub const EFFECT_TAKE_SYMBOL: &str = "sangc_v2_rt_effect_take";

pub const RUNTIME_ERROR_CALL_DEPTH: i64 = 3;
pub const RUNTIME_ERROR_UNHANDLED_EFFECT: i64 = 4;
pub const CALL_STACK_BUDGET_BYTES: i64 = 2 * 1024 * 1024;

const FRAME_BASE_BYTES: i64 = 256;
const FRAME_BYTES_PER_SLOT: i64 = 8;

/// Host behaviour that differs between the JIT and the object backends while
/// the MIR lowering itself stays identical.
pub trait Backend: Module {
    /// Materializes a NUL-terminated literal that the emitted code can pass to
    /// C functions. The JIT borrows the MIR-owned bytes; an object file needs
    /// its own copy because the image runs in a different process.
    fn cstr_address(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        value: &CString,
    ) -> Result<ir::Value>;
}

pub fn cl_type(ty: Type) -> ir::Type {
    match ty {
        Type::Fn(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::I64
        | Type::Buffer
        | Type::Slice
        | Type::Unit
        | Type::CStr => types::I64,
        Type::Bool => types::I8,
        Type::F64 => types::F64,
    }
}

pub fn signature<M: Module>(module: &M, function: &MirFunction) -> ir::Signature {
    sang_signature(module, &function.params, function.return_type)
}

fn sang_signature<M: Module>(module: &M, params: &[Type], result: Type) -> ir::Signature {
    let mut sig = module.make_signature();
    for ty in params {
        sig.params.push(AbiParam::new(cl_type(*ty)));
    }
    sig.params.push(AbiParam::new(types::I64));
    if result.is_aggregate() {
        // The caller owns the result slot. No address into a callee frame escapes.
        sig.params.push(AbiParam::new(types::I64));
    } else {
        sig.returns.push(AbiParam::new(cl_type(result)));
    }
    sig
}

fn frame_cost(function: &MirFunction, structs: &Structs) -> i64 {
    let max_outgoing_args = function
        .blocks
        .iter()
        .flat_map(|block| block.instructions.iter())
        .map(|inst| match inst {
            MirInst::Call { args, dst, .. } | MirInst::CallIndirect { args, dst, .. } => {
                args.len() + 1 + usize::from(function.values[*dst].is_aggregate())
            }
            MirInst::EffectDispatch { args, .. } => args.len() + 2,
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

fn runtime_ref<M: Module>(
    module: &mut M,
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
fn store_value<M: Module>(
    module: &M,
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

fn float_binary(
    builder: &mut FunctionBuilder<'_>,
    op: BinOp,
    a: ir::Value,
    b: ir::Value,
) -> ir::Value {
    match op {
        BinOp::Add => builder.ins().fadd(a, b),
        BinOp::Sub => builder.ins().fsub(a, b),
        BinOp::Mul => builder.ins().fmul(a, b),
        BinOp::Div => builder.ins().fdiv(a, b),
        BinOp::Eq => builder.ins().fcmp(FloatCC::Equal, a, b),
        BinOp::Ne => builder.ins().fcmp(FloatCC::NotEqual, a, b),
        BinOp::Lt => builder.ins().fcmp(FloatCC::LessThan, a, b),
        BinOp::Le => builder.ins().fcmp(FloatCC::LessThanOrEqual, a, b),
        BinOp::Gt => builder.ins().fcmp(FloatCC::GreaterThan, a, b),
        BinOp::Ge => builder.ins().fcmp(FloatCC::GreaterThanOrEqual, a, b),
        BinOp::Rem => unreachable!("validated MIR has no floating-point remainder"),
    }
}

pub struct FunctionLine {
    pub start: u32,
    pub end: u32,
    /// Byte offset in the combined module source space.
    pub source: u32,
}

pub struct FunctionLines {
    pub id: FuncId,
    /// Machine code `[start, end)` ranges paired with source byte offsets.
    pub rows: Vec<FunctionLine>,
}

fn compile_function<M: Backend>(
    module: &mut M,
    function: &MirFunction,
    program: &MirProgram,
    func_id: FuncId,
    ids: &HashMap<String, FuncId>,
    sig: ir::Signature,
) -> Result<Option<FunctionLines>> {
    let structs = &program.structs;
    let mut ctx = module.make_context();
    ctx.func.signature = sig;
    ctx.func.name = UserFuncName::user(0, func_id.as_u32());
    let mut func_ctx = cranelift_frontend::FunctionBuilderContext::new();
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
        let constants = numeric::constant_values(function);
        let invariant_divisors = invariant_div::entry_divisors(function);
        // One preparation per defining block, ahead of every loop that uses
        // the divisor; operations key their lookup by their own operand id.
        let mut divisor_sites: BTreeMap<usize, Vec<(ValueId, ValueId)>> = BTreeMap::new();
        for (operand, site) in &invariant_divisors {
            divisor_sites
                .entry(site.block)
                .or_default()
                .push((*operand, site.value));
        }
        let mut prepared = HashMap::new();
        let mut prepared_values = HashMap::new();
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

        if let Some(debug) = &function.debug {
            builder.set_srcloc(ir::SourceLoc::new(debug.entry));
        }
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
            for (index, inst) in mir_block.instructions.iter().enumerate() {
                if let Some(debug) = &function.debug {
                    builder.set_srcloc(ir::SourceLoc::new(debug.instructions[block_index][index]));
                }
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
                        } else if ty == Type::F64 {
                            builder
                                .ins()
                                .load(types::F64, ir::MemFlagsData::new(), address, 0)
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
                        let address = module.cstr_address(&mut builder, value)?;
                        values.insert(*dst, address);
                    }
                    MirInst::Const { dst, value } => {
                        let v = builder.ins().iconst(cl_type(function.values[*dst]), *value);
                        values.insert(*dst, v);
                    }
                    MirInst::FloatConst { dst, value } => {
                        values.insert(*dst, builder.ins().f64const(*value));
                    }
                    MirInst::Unary { dst, op, value } => {
                        let input = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let v = match op {
                            UnaryOp::Neg if function.values[*value] == Type::F64 => {
                                builder.ins().fneg(input)
                            }
                            UnaryOp::Neg => builder.ins().ineg(input),
                            UnaryOp::ToF64 => builder.ins().fcvt_from_sint(types::F64, input),
                            // Match Rust's constant folding: truncate toward zero,
                            // clamp out-of-range results, and map NaN to zero.
                            UnaryOp::ToI64 => builder.ins().fcvt_to_sint_sat(types::I64, input),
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
                            _ if function.values[*left] == Type::F64 => {
                                float_binary(&mut builder, *op, a, b)
                            }
                            BinOp::Add => builder.ins().iadd(a, b),
                            BinOp::Sub => builder.ins().isub(a, b),
                            BinOp::Mul => builder.ins().imul(a, b),
                            BinOp::Div | BinOp::Rem if prepared.contains_key(right) => {
                                invariant_div::lower(&mut builder, &prepared[right], *op, a, b)
                            }
                            BinOp::Div | BinOp::Rem => match constants.get(right) {
                                Some(&c) if c != 0 => {
                                    numeric::lower_constant(&mut builder, *op, a, c)
                                }
                                _ => numeric::lower_dynamic(&mut builder, *op, a, b),
                            },
                            BinOp::Eq => builder.ins().icmp(IntCC::Equal, a, b),
                            BinOp::Ne => builder.ins().icmp(IntCC::NotEqual, a, b),
                            BinOp::Lt => builder.ins().icmp(IntCC::SignedLessThan, a, b),
                            BinOp::Le => builder.ins().icmp(IntCC::SignedLessThanOrEqual, a, b),
                            BinOp::Gt => builder.ins().icmp(IntCC::SignedGreaterThan, a, b),
                            BinOp::Ge => builder.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                        };
                        values.insert(*dst, v);
                    }
                    MirInst::FuncAddr {
                        dst,
                        function: name,
                    } => {
                        let id = ids
                            .get(name)
                            .copied()
                            .ok_or_else(|| Error::new("internal unknown function address"))?;
                        let reference = module.declare_func_in_func(id, builder.func);
                        values.insert(*dst, builder.ins().func_addr(types::I64, reference));
                    }
                    MirInst::CallIndirect { dst, callee, args } => {
                        let signature = structs
                            .function_signature(function.values[*callee])
                            .ok_or_else(|| {
                                Error::new("internal invalid indirect call signature")
                            })?;
                        let sig = builder.import_signature(sang_signature(
                            module,
                            &signature.params,
                            signature.result,
                        ));
                        let mut call_args = args.iter().map(|arg| values[arg]).collect::<Vec<_>>();
                        call_args.push(fuel);
                        let slot = signature.result.is_aggregate().then(|| {
                            let slot =
                                aggregate_slot(&mut builder, structs.words(signature.result));
                            call_args.push(slot);
                            slot
                        });
                        let call = builder.ins().call_indirect(sig, values[callee], &call_args);
                        values.insert(*dst, slot.unwrap_or_else(|| builder.inst_results(call)[0]));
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
                        let library = program.structs.runtime.contains_key(callee);
                        if library && callee.starts_with("str_keep.") {
                            let ty = function.values[args[1]];
                            let words = if ty.is_aggregate() {
                                structs.words(ty)
                            } else {
                                0
                            };
                            call_args.push(builder.ins().iconst(types::I64, words as i64));
                        }
                        if !library {
                            call_args.push(fuel);
                        }
                        let ty = function.values[*dst];
                        let result = if ty.is_aggregate() {
                            let slot = aggregate_slot(&mut builder, structs.words(ty));
                            call_args.push(slot);
                            builder.ins().call(local_callee, &call_args);
                            slot
                        } else {
                            let call = builder.ins().call(local_callee, &call_args);
                            let value = builder.inst_results(call)[0];
                            if library && ty == Type::Bool {
                                builder.ins().ireduce(types::I8, value)
                            } else {
                                value
                            }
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
                        let result = buffer_access::lower_len(&mut builder, callee, buffer);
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
                        let result = buffer_access::lower_load(&mut builder, callee, buffer, index);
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
                        buffer_access::lower_store(&mut builder, callee, buffer, index, value);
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
                    MirInst::HandlerEnter {
                        dst,
                        effect,
                        site,
                        captures,
                        ..
                    } => {
                        // The frame lives in this function's stack: the runtime
                        // only links it, so entering a handler allocates nothing.
                        let words = FRAME_CAPTURE_BASE + captures.len();
                        let slot = builder.create_sized_stack_slot(ir::StackSlotData::new(
                            ir::StackSlotKind::ExplicitSlot,
                            (words * 8) as u32,
                            3,
                        ));
                        let frame = builder.ins().stack_addr(types::I64, slot, 0);
                        let flags = ir::MemFlagsData::new();
                        let effect_id = builder.ins().iconst(types::I64, *effect as i64);
                        builder.ins().store(
                            flags,
                            effect_id,
                            frame,
                            (FRAME_EFFECT_WORD * 8) as i32,
                        );
                        let site_id = builder.ins().iconst(types::I64, *site as i64);
                        builder
                            .ins()
                            .store(flags, site_id, frame, (FRAME_SITE_WORD * 8) as i32);
                        let clear = builder.ins().iconst(types::I64, 0);
                        builder
                            .ins()
                            .store(flags, clear, frame, (FRAME_TAG_WORD * 8) as i32);
                        builder
                            .ins()
                            .store(flags, clear, frame, (FRAME_VALUE_WORD * 8) as i32);
                        for (index, capture) in captures.iter().enumerate() {
                            let value = values
                                .get(capture)
                                .copied()
                                .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                            builder.ins().store(
                                flags,
                                value,
                                frame,
                                ((FRAME_CAPTURE_BASE + index) * 8) as i32,
                            );
                        }
                        let push = runtime_ref(module, &mut builder, ids, EFFECT_PUSH_SYMBOL)?;
                        builder.ins().call(push, &[frame]);
                        values.insert(*dst, frame);
                    }
                    MirInst::HandlerExit { frame } => {
                        let frame = values
                            .get(frame)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let pop = runtime_ref(module, &mut builder, ids, EFFECT_POP_SYMBOL)?;
                        builder.ins().call(pop, &[frame]);
                    }
                    MirInst::EffectFind { dst, effect } => {
                        let effect_id = builder.ins().iconst(types::I64, *effect as i64);
                        let find = runtime_ref(module, &mut builder, ids, EFFECT_FIND_SYMBOL)?;
                        let call = builder.ins().call(find, &[effect_id]);
                        let result =
                            builder.inst_results(call).first().copied().ok_or_else(|| {
                                Error::new("internal effect lookup without result")
                            })?;
                        values.insert(*dst, result);
                    }
                    MirInst::EffectPending { dst } => {
                        let pending =
                            runtime_ref(module, &mut builder, ids, EFFECT_PENDING_SYMBOL)?;
                        let call = builder.ins().call(pending, &[]);
                        let result = builder
                            .inst_results(call)
                            .first()
                            .copied()
                            .ok_or_else(|| Error::new("internal abort state without result"))?;
                        values.insert(*dst, result);
                    }
                    MirInst::EffectTake { dst } => {
                        let take = runtime_ref(module, &mut builder, ids, EFFECT_TAKE_SYMBOL)?;
                        let call = builder.ins().call(take, &[]);
                        let result =
                            builder.inst_results(call).first().copied().ok_or_else(|| {
                                Error::new("internal abort payload without result")
                            })?;
                        values.insert(*dst, result);
                    }
                    MirInst::EffectAbort { frame, value } => {
                        let frame = values
                            .get(frame)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let value = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let abort = runtime_ref(module, &mut builder, ids, EFFECT_ABORT_SYMBOL)?;
                        builder.ins().call(abort, &[frame, value]);
                    }
                    MirInst::EffectDispatch {
                        frame,
                        dispatch,
                        args,
                    } => {
                        let callee_id = ids.get(dispatch).copied().ok_or_else(|| {
                            Error::new("internal unknown effect dispatch function")
                        })?;
                        let dispatch_ref = module.declare_func_in_func(callee_id, builder.func);
                        let mut call_args = Vec::with_capacity(args.len() + 2);
                        call_args.push(
                            values
                                .get(frame)
                                .copied()
                                .ok_or_else(|| Error::new("internal unresolved MIR value"))?,
                        );
                        for arg in args {
                            call_args.push(
                                values
                                    .get(arg)
                                    .copied()
                                    .ok_or_else(|| Error::new("internal unresolved MIR value"))?,
                            );
                        }
                        call_args.push(fuel);
                        builder.ins().call(dispatch_ref, &call_args);
                    }
                    MirInst::FrameLoad { dst, frame, offset } => {
                        let frame = values
                            .get(frame)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let value = builder.ins().load(
                            types::I64,
                            ir::MemFlagsData::new(),
                            frame,
                            (*offset * 8) as i32,
                        );
                        values.insert(*dst, value);
                    }
                    MirInst::FrameStore {
                        frame,
                        offset,
                        value,
                    } => {
                        let frame = values
                            .get(frame)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        let value = values
                            .get(value)
                            .copied()
                            .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                        builder.ins().store(
                            ir::MemFlagsData::new(),
                            value,
                            frame,
                            (*offset * 8) as i32,
                        );
                    }
                }
            }
            if let Some(sites) = divisor_sites.get(&block_index) {
                for &(operand, value) in sites {
                    let divisor = prepared_values
                        .entry(value)
                        .or_insert_with(|| invariant_div::prepare(&mut builder, values[&value]));
                    prepared.insert(operand, divisor.clone());
                }
            }
            if let Some(debug) = &function.debug {
                builder.set_srcloc(ir::SourceLoc::new(debug.terminators[block_index]));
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
                // An aborted handler leaves through the normal return; the
                // runtime abort state tells each caller to keep unwinding.
                Terminator::Propagate => {
                    if result_ptr.is_some() {
                        builder.ins().return_(&[]);
                    } else {
                        let zero = if function.return_type == Type::F64 {
                            builder.ins().f64const(0.0)
                        } else {
                            builder.ins().iconst(cl_type(function.return_type), 0)
                        };
                        builder.ins().return_(&[zero]);
                    }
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
    let lines = if function.debug.is_some() {
        let code = ctx
            .compiled_code()
            .ok_or_else(|| Error::new("missing compiled debug code"))?;
        let mut rows: Vec<FunctionLine> = Vec::new();
        for loc in code.buffer.get_srclocs_sorted() {
            let source = loc.loc.as_abs();
            if source.is_default() || loc.start >= loc.end {
                continue;
            }
            let mut start = loc.start;
            let end = loc.end;
            let source = source.bits();
            if let Some(last) = rows.last_mut() {
                if start < last.end {
                    start = last.end;
                }
                if start >= end {
                    continue;
                }
                if start == last.end && source == last.source {
                    last.end = end;
                    continue;
                }
            }
            rows.push(FunctionLine { start, end, source });
        }
        Some(FunctionLines { id: func_id, rows })
    } else {
        None
    };
    module.clear_context(&mut ctx);
    Ok(lines)
}

/// Declares the runtime helpers every backend links against.
pub fn declare_runtime<M: Module>(module: &mut M, ids: &mut HashMap<String, FuncId>) -> Result<()> {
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
    declare(EFFECT_PUSH_SYMBOL, 1, false)?;
    declare(EFFECT_POP_SYMBOL, 1, false)?;
    declare(EFFECT_FIND_SYMBOL, 1, true)?;
    declare(EFFECT_PENDING_SYMBOL, 0, true)?;
    declare(EFFECT_ABORT_SYMBOL, 2, false)?;
    declare(EFFECT_TAKE_SYMBOL, 0, true)?;
    Ok(())
}

/// Declare imports in deterministic order, even if optimization removed a call.
pub fn declare_externs<M: Module>(
    module: &mut M,
    externs: &BTreeMap<String, ExternSignature>,
    ids: &mut HashMap<String, FuncId>,
    linkage: Linkage,
) -> Result<()> {
    for (name, external) in externs {
        let abi_param = |ty: CType| match ty {
            CType::I32 => AbiParam::new(types::I32).sext(),
            CType::I64 | CType::CStr => AbiParam::new(types::I64),
        };
        let mut sig = module.make_signature();
        sig.params
            .extend(external.params.iter().copied().map(abi_param));
        sig.returns.push(abi_param(external.result));
        let id = module
            .declare_function(name, linkage, &sig)
            .map_err(|e| Error::new(format!("Cranelift extern declaration failed: {e}")))?;
        ids.insert(name.clone(), id);
    }
    Ok(())
}

/// Declares every MIR function, returning its signature in program order.
pub fn declare_program<M: Module>(
    module: &mut M,
    program: &MirProgram,
    ids: &mut HashMap<String, FuncId>,
    symbol: impl Fn(&str) -> (String, Linkage),
) -> Result<Vec<ir::Signature>> {
    for (name, signature) in &program.structs.runtime {
        let mut sig = module.make_signature();
        sig.params
            .resize(signature.params.len(), AbiParam::new(types::I64));
        if name.starts_with("str_keep.") {
            sig.params.push(AbiParam::new(types::I64));
        }
        // Runtime results use the same caller-owned aggregate slot as Sang calls.
        if signature.result.is_aggregate() {
            sig.params.push(AbiParam::new(types::I64));
        } else {
            sig.returns.push(AbiParam::new(types::I64));
        }
        let symbol = name.split('.').next().unwrap();
        let id = module
            .declare_function(&format!("sangc_v2_rt_{symbol}"), Linkage::Import, &sig)
            .map_err(|e| Error::new(format!("Cranelift library declaration failed: {e}")))?;
        ids.insert(name.clone(), id);
    }
    let mut signatures = Vec::new();
    for function in &program.functions {
        let sig = signature(module, function);
        let (name, linkage) = symbol(&function.name);
        let id = module
            .declare_function(&name, linkage, &sig)
            .map_err(|e| Error::new(format!("Cranelift declaration failed: {e}")))?;
        ids.insert(function.name.clone(), id);
        signatures.push(sig);
    }
    Ok(signatures)
}

/// Lowers and defines every MIR function into `module`.
pub fn compile_program<M: Backend>(
    module: &mut M,
    program: &MirProgram,
    ids: &HashMap<String, FuncId>,
    signatures: &[ir::Signature],
) -> Result<Vec<FunctionLines>> {
    let mut lines = Vec::new();
    for (function, sig) in program.functions.iter().zip(signatures) {
        let id = ids
            .get(&function.name)
            .copied()
            .ok_or_else(|| Error::new("internal missing function declaration"))?;
        if let Some(info) = compile_function(module, function, program, id, ids, sig.clone())? {
            lines.push(info);
        }
    }
    Ok(lines)
}
