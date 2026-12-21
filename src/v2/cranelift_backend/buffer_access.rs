//! Inlined buffer access with the runtime's exact bounds checks.
//!
//! Each buffer value points to a stable descriptor in the owning frame.
//! Load the payload pointer at the access itself: an intervening push,
//! including one in the RHS of an assignment, can replace the storage.
//!
//! `buffer_load`, `buffer_store` and `buffer_len` in the runtimes check, in
//! order, a null pointer ("null buffer") and then the index bounds
//! ("index out of bounds"). For a live owned buffer of known length,
//! range analysis may already have proved the index valid. Otherwise the
//! generated code checks the condition inline and delegates failures to
//! the runtime helper on a cold block to preserve diagnostics.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;

use crate::v2::jit::buffer::Buffer;
use crate::v2::syntax::Elem;

const LEN_OFFSET: i32 = core::mem::offset_of!(Buffer, len) as i32;
const DATA_OFFSET: i32 = core::mem::offset_of!(Buffer, data) as i32;
const CAPACITY_OFFSET: i32 = core::mem::offset_of!(Buffer, capacity) as i32;
pub(super) const DESCRIPTOR_WORDS: usize = core::mem::size_of::<Buffer>() / 8;

fn descriptor_flags(fixed_storage: bool) -> ir::MemFlagsData {
    if fixed_storage {
        ir::MemFlagsData::trusted().with_readonly(true)
    } else {
        ir::MemFlagsData::new()
    }
}

/// The worker runtime has already validated the borrow and its non-null header.
pub(super) fn length(builder: &mut FunctionBuilder<'_>, buffer: ir::Value) -> ir::Value {
    builder.ins().load(
        types::I64,
        ir::MemFlagsData::trusted().with_readonly(true),
        buffer,
        LEN_OFFSET,
    )
}

/// Load the payload pointer from a validated, immutable buffer descriptor.
pub(super) fn data_ptr(builder: &mut FunctionBuilder<'_>, buffer: ir::Value) -> ir::Value {
    builder.ins().load(
        types::I64,
        ir::MemFlagsData::trusted().with_readonly(true),
        buffer,
        DATA_OFFSET,
    )
}

/// Used only inside a loop guarded by 0 <= index < index + 2 <= len.
pub(super) fn load_pair_from_ptr(
    builder: &mut FunctionBuilder<'_>,
    data: ir::Value,
    index: ir::Value,
) -> ir::Value {
    let scale = builder.ins().iconst(types::I64, 3);
    let scaled = builder.ins().ishl(index, scale);
    let address = builder.ins().iadd(data, scaled);
    builder
        .ins()
        .load(types::I64X2, ir::MemFlagsData::new(), address, 0)
}

/// Address of the payload element `index`, for an index already proven to be
/// in bounds. The scaling cannot overflow for a live buffer, whose
/// payload contains at least `8 * index + 8` valid bytes.
fn element_address(
    builder: &mut FunctionBuilder<'_>,
    buffer: ir::Value,
    index: ir::Value,
    elem: Elem,
    fixed_storage: bool,
) -> ir::Value {
    let scaled = match elem {
        Elem::I64 => {
            let scale = builder.ins().iconst(types::I64, 3);
            builder.ins().ishl(index, scale)
        }
        Elem::U8 => index,
    };
    let data = builder.ins().load(
        types::I64,
        descriptor_flags(fixed_storage),
        buffer,
        DATA_OFFSET,
    );
    builder.ins().iadd(data, scaled)
}

fn load_element(builder: &mut FunctionBuilder<'_>, elem: Elem, address: ir::Value) -> ir::Value {
    let flags = ir::MemFlagsData::new();
    match elem {
        Elem::I64 => builder.ins().load(types::I64, flags, address, 0),
        Elem::U8 => builder.ins().uload8(types::I64, flags, address, 0),
    }
}

/// A byte store keeps only the low eight bits of `value`.
fn store_element(
    builder: &mut FunctionBuilder<'_>,
    elem: Elem,
    value: ir::Value,
    address: ir::Value,
) {
    let flags = ir::MemFlagsData::new();
    match elem {
        Elem::I64 => builder.ins().store(flags, value, address, 0),
        Elem::U8 => builder.ins().istore8(flags, value, address, 0),
    };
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
    elem: Elem,
    buffer: ir::Value,
    index: ir::Value,
    proven: bool,
    non_null: bool,
    fixed_storage: bool,
) -> ir::Value {
    let desc_flags = descriptor_flags(fixed_storage);
    if proven {
        let address = element_address(builder, buffer, index, elem, fixed_storage);
        return load_element(builder, elem, address);
    }
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    let result = builder.append_block_param(merge, types::I64);
    if non_null {
        let len = builder
            .ins()
            .load(types::I64, desc_flags, buffer, LEN_OFFSET);
        let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, index, len);
        builder.ins().brif(in_bounds, data, &[], cold, &[]);
    } else {
        let head = null_and_non_negative(builder, buffer, index);
        let bounds = builder.create_block();
        builder.ins().brif(head, bounds, &[], cold, &[]);

        builder.switch_to_block(bounds);
        let len = builder
            .ins()
            .load(types::I64, desc_flags, buffer, LEN_OFFSET);
        let in_bounds = builder.ins().icmp(IntCC::SignedLessThan, index, len);
        builder.ins().brif(in_bounds, data, &[], cold, &[]);
    }

    builder.switch_to_block(data);
    let address = element_address(builder, buffer, index, elem, fixed_storage);
    let fast = load_element(builder, elem, address);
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
    elem: Elem,
    buffer: ir::Value,
    index: ir::Value,
    value: ir::Value,
    proven: bool,
    non_null: bool,
    fixed_storage: bool,
) {
    let desc_flags = descriptor_flags(fixed_storage);
    if proven {
        let address = element_address(builder, buffer, index, elem, fixed_storage);
        store_element(builder, elem, value, address);
        return;
    }
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    if non_null {
        let len = builder
            .ins()
            .load(types::I64, desc_flags, buffer, LEN_OFFSET);
        let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, index, len);
        builder.ins().brif(in_bounds, data, &[], cold, &[]);
    } else {
        let head = null_and_non_negative(builder, buffer, index);
        let bounds = builder.create_block();
        builder.ins().brif(head, bounds, &[], cold, &[]);

        builder.switch_to_block(bounds);
        let len = builder
            .ins()
            .load(types::I64, desc_flags, buffer, LEN_OFFSET);
        let in_bounds = builder.ins().icmp(IntCC::SignedLessThan, index, len);
        builder.ins().brif(in_bounds, data, &[], cold, &[]);
    }

    builder.switch_to_block(data);
    let address = element_address(builder, buffer, index, elem, fixed_storage);
    store_element(builder, elem, value, address);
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

/// Fills a non-owning view descriptor: zero capacity makes release a no-op.
pub(super) fn write_view(
    builder: &mut FunctionBuilder<'_>,
    descriptor: ir::Value,
    len: ir::Value,
    data: ir::Value,
) {
    let flags = ir::MemFlagsData::new();
    let zero = builder.ins().iconst(types::I64, 0);
    builder.ins().store(flags, len, descriptor, LEN_OFFSET);
    builder.ins().store(flags, data, descriptor, DATA_OFFSET);
    builder.ins().store(flags, zero, descriptor, CAPACITY_OFFSET);
}

/// Lowers `base[start..end]` into `out` with the runtime's exact check.
///
/// `0 <= start <= end <= len` reduces to two unsigned comparisons. Failures
/// reach the runtime helper on a cold block to preserve its diagnostics.
pub(super) fn lower_subslice(
    builder: &mut FunctionBuilder<'_>,
    slow_path: ir::FuncRef,
    out: ir::Value,
    base: ir::Value,
    start: ir::Value,
    end: ir::Value,
    width: i64,
) {
    let zero = builder.ins().iconst(types::I64, 0);
    let not_null = builder.ins().icmp(IntCC::NotEqual, base, zero);
    let bounds = builder.create_block();
    let fast = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    builder.ins().brif(not_null, bounds, &[], cold, &[]);

    builder.switch_to_block(bounds);
    let len = builder
        .ins()
        .load(types::I64, ir::MemFlagsData::new(), base, LEN_OFFSET);
    let end_ok = builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, end, len);
    let start_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, start, end);
    let in_bounds = builder.ins().band(end_ok, start_ok);
    builder.ins().brif(in_bounds, fast, &[], cold, &[]);

    builder.switch_to_block(fast);
    let count = builder.ins().isub(end, start);
    let data = builder
        .ins()
        .load(types::I64, ir::MemFlagsData::new(), base, DATA_OFFSET);
    let offset = builder.ins().imul_imm_s(start, width);
    let address = builder.ins().iadd(data, offset);
    write_view(builder, out, count, address);
    builder.ins().jump(merge, &[]);

    builder.switch_to_block(cold);
    let width = builder.ins().iconst(types::I64, width);
    builder
        .ins()
        .call(slow_path, &[out, base, start, end, width]);
    builder.ins().jump(merge, &[]);

    builder.switch_to_block(merge);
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
