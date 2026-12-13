use super::error::{Error, Result};
use super::hir::Type;
use super::mir::{MirFunction, MirInst, MirProgram, Terminator, ValueId};
use super::syntax::{BinOp, UnaryOp};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, UserFuncName};
use cranelift_codegen::settings::Configurable;
use cranelift_codegen::{ir, settings};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module};
use std::collections::HashMap;

const RUNTIME_ERROR_SYMBOL: &str = "$sangc_runtime_error";
const RUNTIME_ERROR_CALL_DEPTH: i64 = 3;
const CALL_STACK_BUDGET_BYTES: i64 = 2 * 1024 * 1024;
const FRAME_BASE_BYTES: i64 = 256;
const FRAME_BYTES_PER_SLOT: i64 = 8;

extern "C" fn sangc_runtime_error(code: i64) {
    match code {
        1 => eprintln!("sang runtime error: division by zero"),
        2 => eprintln!("sang runtime error: integer division overflow"),
        RUNTIME_ERROR_CALL_DEPTH => eprintln!("sang runtime error: maximum call depth exceeded"),
        _ => eprintln!("sang runtime error: unknown runtime error {code}"),
    }
    std::process::exit(1);
}

fn cl_type(ty: Type) -> ir::Type {
    match ty {
        Type::I64 => types::I64,
        Type::Bool => types::I8,
    }
}

fn signature(module: &JITModule, function: &MirFunction) -> ir::Signature {
    let mut sig = module.make_signature();
    for _ in &function.params {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.params.push(AbiParam::new(types::I64));
    sig.returns.push(AbiParam::new(types::I64));
    sig
}

fn frame_cost(function: &MirFunction) -> i64 {
    let max_outgoing_args = function
        .blocks
        .iter()
        .flat_map(|block| block.instructions.iter())
        .map(|inst| match inst {
            MirInst::Call { args, .. } => args.len() + 1,
            _ => 0,
        })
        .max()
        .unwrap_or(0);
    let slots = function
        .values
        .len()
        .saturating_add(max_outgoing_args)
        .saturating_add(1);
    FRAME_BASE_BYTES.saturating_add(
        i64::try_from(slots)
            .unwrap_or(i64::MAX / FRAME_BYTES_PER_SLOT)
            .saturating_mul(FRAME_BYTES_PER_SLOT),
    )
}

fn compile_function(
    module: &mut JITModule,
    function: &MirFunction,
    func_id: FuncId,
    ids: &HashMap<String, FuncId>,
    sig: ir::Signature,
) -> Result<()> {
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
        let mut prologue_args = Vec::new();
        for ty in &function.params {
            prologue_args.push(builder.append_block_param(prologue, cl_type(*ty)));
        }
        let prologue_fuel = builder.append_block_param(prologue, types::I64);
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
        let cost = builder.ins().iconst(types::I64, frame_cost(function));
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
        let runtime_id = ids
            .get(RUNTIME_ERROR_SYMBOL)
            .copied()
            .ok_or_else(|| Error::new("internal missing runtime error import"))?;
        let runtime = module.declare_func_in_func(runtime_id, builder.func);
        let code = builder.ins().iconst(types::I64, RUNTIME_ERROR_CALL_DEPTH);
        builder.ins().call(runtime, &[code]);
        builder.ins().trap(ir::TrapCode::unwrap_user(1));

        for (block_index, mir_block) in function.blocks.iter().enumerate() {
            builder.switch_to_block(blocks[block_index]);
            for inst in &mir_block.instructions {
                match inst {
                    MirInst::Const { dst, value } => {
                        let v = builder.ins().iconst(types::I64, *value);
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
                        call_args.push(fuel);
                        let call = builder.ins().call(local_callee, &call_args);
                        let results = builder.inst_results(call);
                        let Some((_, result)) = results.iter().enumerate().next() else {
                            return Err(Error::new("internal call produced no result"));
                        };
                        values.insert(*dst, *result);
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
                    let runtime_id = ids
                        .get(RUNTIME_ERROR_SYMBOL)
                        .copied()
                        .ok_or_else(|| Error::new("internal missing runtime error import"))?;
                    let runtime = module.declare_func_in_func(runtime_id, builder.func);
                    let code = builder.ins().iconst(types::I64, *code);
                    builder.ins().call(runtime, &[code]);
                    builder.ins().trap(ir::TrapCode::unwrap_user(1));
                }
                Terminator::Return { value } => {
                    let value = values
                        .get(value)
                        .copied()
                        .ok_or_else(|| Error::new("internal unresolved MIR value"))?;
                    builder.ins().return_(&[value]);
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
    let mut module = JITModule::new(jit_builder);

    let mut ids = HashMap::new();
    let mut signatures = HashMap::new();
    let mut runtime_sig = module.make_signature();
    runtime_sig.params.push(AbiParam::new(types::I64));
    let runtime_id = module
        .declare_function(RUNTIME_ERROR_SYMBOL, Linkage::Import, &runtime_sig)
        .map_err(|e| Error::new(format!("Cranelift runtime declaration failed: {e}")))?;
    ids.insert(RUNTIME_ERROR_SYMBOL.to_owned(), runtime_id);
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
        compile_function(&mut module, function, id, &ids, sig)?;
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
