//! Check the entire callback graph before optimizations and again afterwards.
//! A missing effect annotation alone says nothing about byte I/O, external
//! symbols or calls through a function pointer.
use super::{
    BinOp, Builder, HirProgram, MirFunction, MirInst, MirProgram, Signature, Terminator, Type,
};
use crate::v2::syntax::Elem;
use crate::v2::error::{Error, Result};
use std::collections::{HashMap, HashSet};

// Only the compiler can introduce '$' in a function name.
pub(super) fn callback(worker: &str) -> Option<&str> {
    worker
        .strip_prefix("$par_sum$")
        .or_else(|| worker.strip_prefix("$par_sum_by$"))
        .or_else(|| worker.strip_prefix("$par_sum_with$"))
}

pub(super) fn verify(program: &MirProgram, hir: &HirProgram) -> Result<()> {
    if !["par_sum", "par_sum_by", "par_sum_with"]
        .iter()
        .any(|&name| program.structs.runtime.contains_key(name))
    {
        return Ok(());
    }
    let functions: HashMap<_, _> = program
        .functions
        .iter()
        .map(|f| (f.name.as_str(), f))
        .collect();
    let mut todo = Vec::new();
    for function in &program.functions {
        let instructions = || function.blocks.iter().flat_map(|b| &b.instructions);
        let addresses: HashMap<_, _> = instructions()
            .filter_map(|inst| match inst {
                MirInst::FuncAddr { dst, function } => Some((*dst, function.as_str())),
                _ => None,
            })
            .collect();
        for inst in instructions() {
            let MirInst::Call {
                function: callee,
                args,
                ..
            } = inst
            else {
                continue;
            };
            if matches!(callee.as_str(), "par_sum" | "par_sum_by" | "par_sum_with") {
                let &target = args.last().and_then(|v| addresses.get(v)).ok_or_else(|| {
                    Error::new("parallel callback must have a known function address")
                })?;
                todo.push((target, callee.as_str() == "par_sum_with"));
            }
        }
    }

    let mut visited = HashSet::new();
    while let Some((name, allow_buffers)) = todo.pop() {
        if !visited.insert((name, allow_buffers)) {
            continue;
        }
        let f = functions
            .get(name)
            .ok_or_else(|| Error::new("unknown parallel callback"))?;
        let reject = |reason: &str| {
            let span = hir
                .functions
                .iter()
                .find(|f| f.name == name)
                .map(|f| f.span.clone())
                .unwrap_or_default();
            Error::at(format!("parallel callback reaches {name}, which uses {reason}. Use only local numeric computations and direct Sang calls"), span)
        };
        // The compiler's slice worker may read its immutable input. A source
        // identifier cannot contain '$', and no user callback gets this type.
        let slice_worker = name.starts_with("$par_sum_by$") || name.starts_with("$par_sum_with$");
        for inst in f.blocks.iter().flat_map(|b| &b.instructions) {
            match inst {
                MirInst::BufferLoad { .. } if slice_worker || allow_buffers => {}
                MirInst::BufferStore { buffer, .. } if allow_buffers => {
                    if f.values[*buffer].is_slice() {
                        return Err(reject("a write to a borrowed slice"));
                    }
                }
                MirInst::BufferAlloc { .. }
                | MirInst::BufferFree { .. }
                | MirInst::Subslice { .. }
                | MirInst::BufferLen { .. }
                    if allow_buffers => {}
                MirInst::Const { .. }
                | MirInst::FloatConst { .. }
                | MirInst::Unary { .. }
                | MirInst::Binary { .. }
                | MirInst::LocalGet { .. }
                | MirInst::LocalSet { .. } => {}
                MirInst::Call { function, .. } if functions.contains_key(function.as_str()) => {
                    todo.push((function.as_str(), allow_buffers));
                }
                MirInst::Call { function, .. } => return Err(reject(function)),
                MirInst::CallIndirect { .. } => return Err(reject("an indirect call")),
                MirInst::ReadByte { .. } => return Err(reject("read_byte")),
                MirInst::WriteByte { .. } => return Err(reject("write_byte")),
                MirInst::Arg { .. } => return Err(reject("arg")),
                _ => return Err(reject("a nonnumeric operation")),
            }
        }
        if !f.values.iter().chain(&f.locals).all(|ty| {
            matches!(ty, Type::I64 | Type::F64 | Type::Bool | Type::Unit)
                || ((slice_worker || allow_buffers) && ty.is_slice())
                || (allow_buffers && ty.is_buffer())
        }) {
            return Err(reject("a nonnumeric value"));
        }
    }
    Ok(())
}

/// Compile one loop per (operation, callback), so the runtime only makes a
/// single indirect call per partition. The ordinary MIR inliner can then
/// substitute the pure callback directly inside this loop.
pub(super) fn lower(program: &mut MirProgram) -> Result<bool> {
    let mut generated = Vec::new();
    let mut seen = HashSet::new();
    for (op, input) in [
        ("par_sum", Type::I64),
        ("par_sum_by", Type::Slice(Elem::I64)),
        ("par_sum_with", Type::Slice(Elem::I64)),
    ] {
        if !program.structs.runtime.contains_key(op) {
            continue;
        }
        let callback = program.structs.function_type(Signature {
            params: vec![Type::I64, Type::I64, input],
            result: Type::I64,
        });
        let signature = program.structs.runtime.get_mut(op).unwrap();
        *signature.params.last_mut().unwrap() = callback;
        for f in &mut program.functions {
            // At this point no optimization or aliasing has taken place.
            // Each accepted callback is a dedicated FuncAddr expression.
            let sites: HashSet<_> = f
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter_map(|inst| match inst {
                    MirInst::Call { function, args, .. } if function == op => args.last().copied(),
                    _ => None,
                })
                .collect();
            if sites.is_empty() {
                continue;
            }
            for inst in f.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
                let MirInst::FuncAddr { dst, function } = inst else {
                    continue;
                };
                if !sites.contains(dst) {
                    continue;
                }
                let name = format!("${op}${function}");
                if seen.insert(name.clone()) {
                    generated.push(worker(name.clone(), function, op, input)?);
                }
                *function = name;
                f.values[*dst] = callback;
            }
        }
    }
    let changed = !generated.is_empty();
    program.functions.extend(generated);
    Ok(changed)
}

fn worker(name: String, map: &str, op: &str, input: Type) -> Result<MirFunction> {
    let abortable = HashSet::new();
    let mut b = Builder::new(&abortable, &[]);
    let entry = b.block();
    let check = b.block();
    let body = b.block();
    let done = b.block();
    let start = b.value(Type::I64);
    let end = b.value(Type::I64);
    let data = b.value(input);
    b.blocks[entry].params = vec![start, end, data];
    let zero = b.const_int(entry, 0);
    b.terminate(
        entry,
        Terminator::Jump {
            target: check,
            args: vec![start, zero],
        },
    )?;
    let i = b.value(Type::I64);
    let total = b.value(Type::I64);
    b.blocks[check].params = vec![i, total];
    let condition = b.binary_inst(check, Type::Bool, BinOp::Lt, i, end);
    b.terminate(
        check,
        Terminator::Branch {
            condition,
            then_target: body,
            then_args: vec![],
            else_target: done,
            else_args: vec![],
        },
    )?;
    let call_args = if op == "par_sum_with" {
        vec![i, data]
    } else if input == Type::Slice(Elem::I64) {
        let dst = b.value(Type::I64);
        b.inst(
            body,
            MirInst::BufferLoad {
                dst,
                buffer: data,
                index: i,
            },
        );
        vec![dst]
    } else {
        vec![i]
    };
    let value = b.value(Type::I64);
    b.inst(
        body,
        MirInst::Call {
            dst: value,
            function: map.into(),
            args: call_args,
        },
    );
    let sum = b.binary_inst(body, Type::I64, BinOp::Add, total, value);
    let one = b.const_int(body, 1);
    let next = b.binary_inst(body, Type::I64, BinOp::Add, i, one);
    b.terminate(
        body,
        Terminator::Jump {
            target: check,
            args: vec![next, sum],
        },
    )?;
    b.terminate(done, Terminator::Return { value: total })?;
    Ok(MirFunction {
        debug: None,
        name,
        params: vec![Type::I64, Type::I64, input],
        return_type: Type::I64,
        values: b.values,
        locals: b.locals,
        blocks: b.blocks,
    })
}
