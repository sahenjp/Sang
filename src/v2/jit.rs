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

extern "C" fn sangc_runtime_error(code: i64) {
    match code {
        1 => eprintln!("sang runtime error: division by zero"),
        2 => eprintln!("sang runtime error: integer division overflow"),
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
    sig.returns.push(AbiParam::new(types::I64));
    sig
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
        let mut blocks = Vec::new();
        for _ in &function.blocks {
            blocks.push(builder.create_block());
        }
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
    // SAFETY: `main` was compiled in this module with no parameters and one
    // i64 return using the target's default C-compatible calling convention.
    // The module outlives the call, so the executable code pointer is valid.
    let main_fn = unsafe { std::mem::transmute::<*const u8, extern "C" fn() -> i64>(ptr) };
    Ok(main_fn())
}
