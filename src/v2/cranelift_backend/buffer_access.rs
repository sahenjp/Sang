//! Inlined buffer access with the runtime's exact bounds checks.
//!
//! A buffer is one `i64` length word followed by the element payload, in both
//! the JIT runtime (`src/v2/jit.rs`, `buffer_data`) and the AOT runtime
//! (`src/v2/runtime_freestanding.rs`, `sangc_v2_rt_buffer_alloc`), and every
//! buffer value in a generated program originates from
//! `sangc_v2_rt_buffer_alloc`, which guarantees a non-negative length word.
//!
//! `buffer_load`, `buffer_store` and `buffer_len` in the runtimes check, in
//! order, a null pointer ("null buffer") and then the index bounds
//! ("index out of bounds"). The generated fast path applies the identical
//! condition and only performs the raw memory access once it holds; any
//! failure is delegated to the unchanged runtime helper on a cold block,
//! which re-runs the same checks and produces the same diagnostic, so the
//! observable behaviour is unchanged for every input.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;

/// Byte offset of the buffer length word relative to the buffer pointer.
const LEN_OFFSET: i32 = 0;
/// Byte offset of the first payload element relative to `buffer + 8 * index`.
const DATA_OFFSET: i32 = 8;

/// Address of the payload element `index`, for an index already proven to be
/// in bounds. The scaling cannot overflow for a live buffer, whose
/// allocation required `8 * index + 8` valid bytes.
fn element_address(
    builder: &mut FunctionBuilder<'_>,
    buffer: ir::Value,
    index: ir::Value,
) -> ir::Value {
    let scale = builder.ins().iconst(types::I64, 3);
    let scaled = builder.ins().ishl(index, scale);
    builder.ins().iadd(buffer, scaled)
}

/// `buffer != 0 && index >= 0`: the checks that need no memory access, so
/// the length word is only read once the pointer is known non-null.
fn null_and_non_negative(
    builder: &mut FunctionBuilder<'_>,
    buffer: ir::Value,
    index: ir::Value,
) -> ir::Value {
    let zero = builder.ins().iconst(types::I64, 0);
    let not_null = builder.ins().icmp(IntCC::NotEqual, buffer, zero);
    let non_negative = builder
        .ins()
        .icmp(IntCC::SignedGreaterThanOrEqual, index, zero);
    builder.ins().band(not_null, non_negative)
}

/// Lowers a buffer load with an inlined check and a cold fallback to the
/// runtime helper, which preserves its diagnostics exactly.
pub(super) fn lower_load(
    builder: &mut FunctionBuilder<'_>,
    slow_path: ir::FuncRef,
    buffer: ir::Value,
    index: ir::Value,
) -> ir::Value {
    let flags = ir::MemFlagsData::new();
    let head = null_and_non_negative(builder, buffer, index);
    let bounds = builder.create_block();
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    let result = builder.append_block_param(merge, types::I64);
    builder.ins().brif(head, bounds, &[], cold, &[]);

    builder.switch_to_block(bounds);
    let len = builder.ins().load(types::I64, flags, buffer, LEN_OFFSET);
    let in_bounds = builder.ins().icmp(IntCC::SignedLessThan, index, len);
    builder.ins().brif(in_bounds, data, &[], cold, &[]);

    builder.switch_to_block(data);
    let address = element_address(builder, buffer, index);
    let fast = builder.ins().load(types::I64, flags, address, DATA_OFFSET);
    builder.ins().jump(merge, &[fast.into()]);

    builder.switch_to_block(cold);
    let call = builder.ins().call(slow_path, &[buffer, index]);
    let slow = builder.inst_results(call)[0];
    builder.ins().jump(merge, &[slow.into()]);

    builder.switch_to_block(merge);
    result
}

/// Lowers a buffer store with an inlined check and a cold fallback to the
/// runtime helper, which preserves its diagnostics exactly.
pub(super) fn lower_store(
    builder: &mut FunctionBuilder<'_>,
    slow_path: ir::FuncRef,
    buffer: ir::Value,
    index: ir::Value,
    value: ir::Value,
) {
    let flags = ir::MemFlagsData::new();
    let head = null_and_non_negative(builder, buffer, index);
    let bounds = builder.create_block();
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    builder.ins().brif(head, bounds, &[], cold, &[]);

    builder.switch_to_block(bounds);
    let len = builder.ins().load(types::I64, flags, buffer, LEN_OFFSET);
    let in_bounds = builder.ins().icmp(IntCC::SignedLessThan, index, len);
    builder.ins().brif(in_bounds, data, &[], cold, &[]);

    builder.switch_to_block(data);
    let address = element_address(builder, buffer, index);
    builder.ins().store(flags, value, address, DATA_OFFSET);
    builder.ins().jump(merge, &[]);

    builder.switch_to_block(cold);
    builder.ins().call(slow_path, &[buffer, index, value]);
    builder.ins().jump(merge, &[]);

    builder.switch_to_block(merge);
}

/// Lowers a buffer length with an inlined null check and a cold fallback to
/// the runtime helper, which preserves its diagnostic exactly.
pub(super) fn lower_len(
    builder: &mut FunctionBuilder<'_>,
    slow_path: ir::FuncRef,
    buffer: ir::Value,
) -> ir::Value {
    let zero = builder.ins().iconst(types::I64, 0);
    let not_null = builder.ins().icmp(IntCC::NotEqual, buffer, zero);
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    let result = builder.append_block_param(merge, types::I64);
    builder.ins().brif(not_null, data, &[], cold, &[]);

    builder.switch_to_block(data);
    let len = builder
        .ins()
        .load(types::I64, ir::MemFlagsData::new(), buffer, LEN_OFFSET);
    builder.ins().jump(merge, &[len.into()]);

    builder.switch_to_block(cold);
    let call = builder.ins().call(slow_path, &[buffer]);
    let slow = builder.inst_results(call)[0];
    builder.ins().jump(merge, &[slow.into()]);

    builder.switch_to_block(merge);
    result
}

#[cfg(test)]
mod tests {
    use crate::v2::{hir, jit, syntax};

    fn run(source: &str, args: &[&str]) -> i64 {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let program = crate::v2::mir::build(&hir).unwrap();
        let owned: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
        jit::execute_with_args(&program, &owned).unwrap()
    }

    #[test]
    fn inlined_access_reads_and_writes_boundaries() {
        let source = "fn main() i64 {
            let n = arg(0);
            mut b = buffer(n, 0);
            b[0] = 17;
            b[n - 1] = 23;
            b[0] + b[n - 1] + len(b)
        }";
        assert_eq!(run(source, &["5"]), 45);
        assert_eq!(
            run(source, &["1"]),
            47,
            "first and last element coincide, so both stores hit it"
        );
    }

    #[test]
    fn inlined_access_keeps_values_across_many_indices() {
        let source = "fn main() i64 {
            let n = arg(0);
            mut b = buffer(n, 0);
            mut sum = 0;
            for i in 0..n {
                b[i] = i % 17;
                sum = sum + b[i]
            }
            sum
        }";
        assert_eq!(run(source, &["64"]), (0..64).map(|i| i % 17).sum::<i64>());
        assert_eq!(run(source, &["3"]), 3);
    }

    #[test]
    fn inlined_len_reports_the_allocation_size() {
        let source = "fn main() i64 { let b = buffer(arg(0), 0); len(b) }";
        assert_eq!(run(source, &["0"]), 0);
        assert_eq!(run(source, &["9"]), 9);
    }
}
