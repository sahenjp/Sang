//! Inlined `str_byte_at` when a dominating `str_len` exists on the same
//! immutable string value.
//!
//! Sang `str` values are immutable NUL-terminated byte strings whose runtime
//! length is always in `0..=i64::MAX`. Without knowing the length ahead of
//! time, `sangc_v2_rt_str_byte_at(s, idx)` rescans `s` from byte 0 on every
//! call, turning byte-by-byte loops into quadratic time.
//!
//! When a dominating `str_len(s)` call already produced the length of the exact
//! same string value, we check `0 <= idx < known_len` inline (as an unsigned
//! comparison `idx < known_len`, which is equivalent because `known_len >= 0`)
//! and load the unsigned byte directly. Out-of-bounds indices branch to a cold
//! block that calls `sangc_v2_rt_str_byte_at(s, idx)`, preserving the exact
//! runtime trap and diagnostic in both JIT and AOT.

use crate::v2::hir::Type;
use crate::v2::mir::cfg::{compute_cfg, compute_dominators, dominates, MAX_BLOCKS};
use crate::v2::mir::{BlockId, LocalId, MirFunction, MirInst, MirProgram, ValueId};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{self, types, InstBuilder};
use cranelift_frontend::FunctionBuilder;
use std::collections::{HashMap, VecDeque};

type LenSite = (BlockId, usize, ValueId);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fact<T: Copy + Eq> {
    Known(T),
    Unknown,
}

fn join_fact<T: Copy + Eq>(current: &mut Fact<T>, incoming: Fact<T>) -> bool {
    let next = match (*current, incoming) {
        (Fact::Known(a), Fact::Known(b)) if a == b => Fact::Known(a),
        _ => Fact::Unknown,
    };
    if *current != next {
        *current = next;
        true
    } else {
        false
    }
}

fn merge_state<T: Copy + Eq>(slot: &mut Option<Vec<Fact<T>>>, incoming: &[Fact<T>]) -> bool {
    match slot {
        None => {
            *slot = Some(incoming.to_vec());
            true
        }
        Some(current) => {
            let mut changed = false;
            for (dst, &src) in current.iter_mut().zip(incoming) {
                changed |= join_fact(dst, src);
            }
            changed
        }
    }
}

fn runtime_str_len(function: &MirFunction, inst: &MirInst) -> Option<(ValueId, ValueId)> {
    if let MirInst::Call {
        dst,
        function: callee,
        args,
    } = inst
    {
        if callee == "str_len"
            && args.len() == 1
            && function.values.get(args[0]) == Some(&Type::CStr)
            && function.values.get(*dst) == Some(&Type::I64)
        {
            return Some((args[0], *dst));
        }
    }
    None
}

fn runtime_str_byte_at(function: &MirFunction, inst: &MirInst) -> Option<ValueId> {
    if let MirInst::Call {
        dst,
        function: callee,
        args,
    } = inst
    {
        if callee == "str_byte_at"
            && args.len() == 2
            && function.values.get(args[0]) == Some(&Type::CStr)
            && function.values.get(*dst) == Some(&Type::I64)
        {
            return Some(args[0]);
        }
    }
    None
}

fn strictly_dominates(
    doms: &[Vec<u64>],
    def: (BlockId, usize),
    use_site: (BlockId, usize),
) -> bool {
    dominates(doms, def.0, use_site.0) && (def.0 != use_site.0 || def.1 < use_site.1)
}

fn resolve_chain(map: &HashMap<ValueId, ValueId>, mut value: ValueId) -> ValueId {
    let mut steps = 0;
    while let Some(&next) = map.get(&value) {
        if next == value || steps > map.len() {
            break;
        }
        value = next;
        steps += 1;
    }
    value
}

/// Maps every reachable block parameter whose non-self incoming edges all
/// supply the same dominating SSA value to that value (for example, arguments
/// forwarded into an inlined callee or loop-invariant parameters).
fn uniform_params(
    function: &MirFunction,
    reachable: &[bool],
    predecessors: &[Vec<BlockId>],
    doms: &[Vec<u64>],
) -> HashMap<ValueId, ValueId> {
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        if !reachable[block_index] {
            continue;
        }
        for &param in &block.params {
            def_block.insert(param, block_index);
        }
        for inst in &block.instructions {
            if let Some(dst) = inst.destination() {
                def_block.insert(dst, block_index);
            }
        }
    }

    enum Uniform {
        Empty,
        Same(ValueId),
        Mixed,
    }

    let mut forward: HashMap<ValueId, ValueId> = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate().skip(1) {
        if !reachable[block_index] {
            continue;
        }
        for (position, &param) in block.params.iter().enumerate() {
            if function.values.get(param) != Some(&Type::CStr) {
                continue;
            }
            let mut common = Uniform::Empty;
            for &pred_index in &predecessors[block_index] {
                let pred = &function.blocks[pred_index];
                let Some(terminator) = &pred.terminator else {
                    continue;
                };
                for (target, args) in terminator.edges() {
                    if target != block_index {
                        continue;
                    }
                    match args.get(position).copied() {
                        Some(arg) if arg == param => {}
                        Some(arg) => match common {
                            Uniform::Empty => common = Uniform::Same(arg),
                            Uniform::Same(existing) if existing == arg => {}
                            _ => common = Uniform::Mixed,
                        },
                        None => common = Uniform::Mixed,
                    }
                }
            }
            if let Uniform::Same(value) = common {
                if value != param
                    && def_block
                        .get(&value)
                        .is_some_and(|&def| def != block_index && dominates(doms, def, block_index))
                {
                    forward.insert(param, value);
                }
            }
        }
    }
    forward
}

// Only string locals need per-block facts. If their table would be too
// large, SSA-only length reuse remains available.
fn string_slots(locals: &[Type], blocks: usize) -> Option<(Vec<Option<usize>>, usize)> {
    let count = locals.iter().filter(|&&ty| ty == Type::CStr).count();
    if count == 0 || blocks.saturating_mul(count) > 512 * 1024 {
        return None;
    }
    let mut next = 0..;
    let slots = locals
        .iter()
        .map(|&ty| if ty == Type::CStr { next.next() } else { None })
        .collect();
    Some((slots, count))
}

/// Resolve reads only after all backedges have contributed to the entry facts.
/// Both passes use the same kill/merge rules and differ in what establishes a fact.
fn local_reads<T: Copy + Eq>(
    function: &MirFunction,
    slots: &[Option<usize>],
    count: usize,
    assigned: impl Fn(ValueId, (BlockId, usize)) -> Fact<T>,
    measured: impl Fn((BlockId, usize)) -> Option<(usize, T)>,
) -> HashMap<ValueId, T> {
    let transfer = |state: &mut [Fact<T>], site, inst: &MirInst| {
        if let MirInst::LocalSet { local, value } = inst {
            if let Some(slot) = slots[*local] {
                state[slot] = assigned(*value, site);
            }
        } else if let Some((slot, fact)) = measured(site) {
            state[slot] = Fact::Known(fact);
        }
    };
    let mut incoming = vec![None; function.blocks.len()];
    incoming[0] = Some(vec![Fact::Unknown; count]);
    let mut work = VecDeque::from([0usize]);
    let mut queued = vec![false; function.blocks.len()];
    while let Some(b) = work.pop_front() {
        queued[b] = false;
        let mut state = incoming[b]
            .clone()
            .expect("queued block has incoming facts");
        let block = &function.blocks[b];
        for (i, inst) in block.instructions.iter().enumerate() {
            transfer(&mut state, (b, i), inst);
        }
        if let Some(term) = &block.terminator {
            for (target, _) in term.edges() {
                if target < incoming.len()
                    && merge_state(&mut incoming[target], &state)
                    && !queued[target]
                {
                    queued[target] = true;
                    work.push_back(target);
                }
            }
        }
    }
    let mut reads = HashMap::new();
    for (b, entry) in incoming.into_iter().enumerate() {
        let Some(mut state) = entry else { continue };
        for (i, inst) in function.blocks[b].instructions.iter().enumerate() {
            if let MirInst::LocalGet { dst, local } = inst {
                if let Some(slot) = slots[*local] {
                    if let Fact::Known(fact) = state[slot] {
                        reads.insert(*dst, fact);
                    }
                }
            }
            transfer(&mut state, (b, i), inst);
        }
    }
    reads
}

/// Maps each optimizable `str_byte_at` call site `(block_index, inst_index)` to
/// the dominating `ValueId` returned by `str_len` on the same immutable string.
pub(super) fn known_lengths(
    function: &MirFunction,
    program: &MirProgram,
) -> HashMap<(BlockId, usize), ValueId> {
    if !program.structs.runtime.contains_key("str_len")
        || !program.structs.runtime.contains_key("str_byte_at")
        || function.blocks.is_empty()
    {
        return HashMap::new();
    }

    let mut has_len = false;
    let mut has_byte_at = false;
    for block in &function.blocks {
        for inst in &block.instructions {
            if runtime_str_len(function, inst).is_some() {
                has_len = true;
            }
            if runtime_str_byte_at(function, inst).is_some() {
                has_byte_at = true;
            }
        }
    }
    if !has_len || !has_byte_at {
        return HashMap::new();
    }

    // Bound the dense dominator table independently of local tracking.
    let blocks = function.blocks.len();
    if blocks > MAX_BLOCKS {
        return HashMap::new();
    }
    let (reachable, predecessors, order) = compute_cfg(function);
    let doms = compute_dominators(&reachable, &predecessors, &order);
    let uniform = uniform_params(function, &reachable, &predecessors, &doms);
    let locals = string_slots(&function.locals, blocks);
    let mut alias = uniform.clone();
    if let Some((slots, count)) = &locals {
        alias.extend(local_reads(
            function,
            slots,
            *count,
            |value, _| Fact::Known(resolve_chain(&uniform, value)),
            |_| None,
        ));
    }

    let canonical = |value: ValueId| resolve_chain(&alias, value);

    // Collect every reachable `str_len` call keyed by its canonical string SSA value.
    let mut ssa_len_sites: HashMap<ValueId, Vec<LenSite>> = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        if !reachable[block_index] {
            continue;
        }
        for (inst_index, inst) in block.instructions.iter().enumerate() {
            if let Some((arg, dst)) = runtime_str_len(function, inst) {
                ssa_len_sites.entry(canonical(arg)).or_default().push((
                    block_index,
                    inst_index,
                    dst,
                ));
            }
        }
    }

    let find_dominating_ssa_len = |value: ValueId, use_site: (BlockId, usize)| -> Option<LenSite> {
        let sites = ssa_len_sites.get(&canonical(value))?;
        sites
            .iter()
            .copied()
            .find(|&(lb, li, _)| lb <= use_site.0 && strictly_dominates(&doms, (lb, li), use_site))
    };

    // Stage 2: Monotonic forward available-length analysis for `CStr` locals.
    // Handles `mut s` whose value came from a merge (so Stage 1 sees `Unknown`)
    // when `str_len(s)` runs without any subsequent `LocalSet` on `s`.
    let mut local_get_len: HashMap<ValueId, LenSite> = HashMap::new();
    if let Some((slots, count)) = &locals {
        // Precompute which `str_len` calls directly measure a `LocalGet(L)` from
        // the same block with no intervening `LocalSet(L)`.
        let mut str_len_for_local: HashMap<(BlockId, usize), (LocalId, ValueId)> = HashMap::new();
        for (block_index, block) in function.blocks.iter().enumerate() {
            if !reachable[block_index] {
                continue;
            }
            let mut live_local_of: HashMap<ValueId, LocalId> = HashMap::new();
            for (inst_index, inst) in block.instructions.iter().enumerate() {
                match inst {
                    MirInst::LocalGet { dst, local } if slots[*local].is_some() => {
                        live_local_of.insert(*dst, *local);
                    }
                    MirInst::LocalSet { local, .. } if slots[*local].is_some() => {
                        live_local_of.retain(|_, l| *l != *local);
                    }
                    _ => {
                        if let Some((arg, dst)) = runtime_str_len(function, inst) {
                            if let Some(&local) = live_local_of.get(&arg) {
                                str_len_for_local.insert((block_index, inst_index), (local, dst));
                            }
                        }
                    }
                }
            }
        }

        local_get_len = local_reads(
            function,
            slots,
            *count,
            |value, site| find_dominating_ssa_len(value, site).map_or(Fact::Unknown, Fact::Known),
            |site| {
                let &(local, dst) = str_len_for_local.get(&site)?;
                Some((slots[local]?, (site.0, site.1, dst)))
            },
        );
    }

    let mut result = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        if !reachable[block_index] {
            continue;
        }
        for (inst_index, inst) in block.instructions.iter().enumerate() {
            let Some(arg) = runtime_str_byte_at(function, inst) else {
                continue;
            };
            let use_site = (block_index, inst_index);
            let site = find_dominating_ssa_len(arg, use_site).or_else(|| {
                let resolved = resolve_chain(&uniform, arg);
                local_get_len
                    .get(&arg)
                    .or_else(|| local_get_len.get(&resolved))
                    .copied()
                    .filter(|&(lb, li, _)| {
                        lb <= block_index && strictly_dominates(&doms, (lb, li), use_site)
                    })
            });
            if let Some((_, _, len_val)) = site {
                result.insert(use_site, len_val);
            }
        }
    }
    result
}

/// Lowers `str_byte_at(string, index)` with an inlined bounds check against
/// `known_len` (from a dominating `str_len(string)`) and a cold fallback to
/// `sangc_v2_rt_str_byte_at`, preserving its exact out-of-bounds diagnostic.
pub(super) fn lower_byte_at(
    builder: &mut FunctionBuilder<'_>,
    slow_path: ir::FuncRef,
    string: ir::Value,
    index: ir::Value,
    known_len: ir::Value,
) -> ir::Value {
    // `known_len` comes from `str_len`, which is guaranteed in `0..=i64::MAX`,
    // so unsigned `index < known_len` holds iff `0 <= index && index < known_len`.
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, index, known_len);
    let data = builder.create_block();
    let cold = builder.create_block();
    let merge = builder.create_block();
    builder.set_cold_block(cold);
    let result = builder.append_block_param(merge, types::I64);
    builder.ins().brif(in_bounds, data, &[], cold, &[]);

    builder.switch_to_block(data);
    let address = builder.ins().iadd(string, index);
    let byte = builder
        .ins()
        .uload8(types::I64, ir::MemFlagsData::new(), address, 0);
    builder.ins().jump(merge, &[byte.into()]);

    builder.switch_to_block(cold);
    let call = builder.ins().call(slow_path, &[string, index]);
    let slow = builder.inst_results(call)[0];
    builder.ins().jump(merge, &[slow.into()]);

    builder.switch_to_block(merge);
    result
}

#[cfg(test)]
mod tests {
    use super::known_lengths;
    use crate::v2::{hir, mir, syntax};

    fn analyze(source: &str, fn_name: &str) -> usize {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        let program = mir::build(&hir).unwrap();
        let function = program
            .functions
            .iter()
            .find(|f| f.name == fn_name)
            .expect("function not found");
        known_lengths(function, &program).len()
    }

    #[test]
    fn only_string_locals_count_toward_the_table_budget() {
        use crate::v2::hir::Type;
        let mut locals = vec![Type::I64; 301];
        locals[175] = Type::CStr;
        let (slots, count) = super::string_slots(&locals, 2048).unwrap();
        assert_eq!(count, 1);
        assert_eq!(slots[175], Some(0));
        assert_eq!(slots.iter().flatten().count(), 1);
        locals[300] = Type::CStr;
        let (slots, count) = super::string_slots(&locals, 2048).unwrap();
        assert_eq!((count, slots[300]), (2, Some(1)));
        assert!(super::string_slots(&[Type::CStr; 257], 2048).is_none());
    }

    #[test]
    fn recognizes_dominating_str_len_in_loop() {
        let source = r#"
fn scan(text str) i64 {
    let n = str_len(text)
    mut i = 0
    mut sum = 0
    while i < n {
        sum = sum + str_byte_at(text, i)
        i = i + 1
    }
    sum
}
fn main() i64 { scan("abc") }
"#;
        assert_eq!(analyze(source, "scan"), 1);
    }

    #[test]
    fn does_not_leak_across_non_dominating_branch() {
        let source = r#"
fn probe(text str, flag i64, idx i64) i64 {
    let x = if flag == 1 { str_len(text) } else { 0 }
    x + str_byte_at(text, idx)
}
fn main() i64 { probe("abc", arg(0), arg(1)) }
"#;
        assert_eq!(analyze(source, "probe"), 0);
    }

    #[test]
    fn does_not_reuse_length_for_different_string() {
        let source = r#"
fn probe(a str, b str, idx i64) i64 {
    let n = str_len(a)
    n + str_byte_at(b, idx)
}
fn main() i64 { probe("hello", "hi", arg(0)) }
"#;
        assert_eq!(analyze(source, "probe"), 0);
    }

    #[test]
    fn does_not_reuse_length_after_reassignment() {
        let source = r#"
fn straight(idx i64) i64 {
    mut s = "hello"
    let n = str_len(s)
    s = "hi"
    n + str_byte_at(s, idx)
}
fn conditional(flag i64, idx i64) i64 {
    mut s = "hello"
    let n = str_len(s)
    if flag == 1 {
        s = "hi"
        0
    } else {
        0
    }
    n + str_byte_at(s, idx)
}
fn in_loop(idx i64) i64 {
    mut s = "hello"
    let n = str_len(s)
    mut i = 0
    mut acc = 0
    while i < 2 {
        acc = acc + str_byte_at(s, idx)
        s = "hi"
        i = i + 1
    }
    n + acc
}
fn main() i64 { straight(0) + conditional(0, 0) + in_loop(0) }
"#;
        assert_eq!(analyze(source, "straight"), 0);
        assert_eq!(analyze(source, "conditional"), 0);
        assert_eq!(analyze(source, "in_loop"), 0);
    }

    #[test]
    fn optimizes_unreassigned_mut_string_and_post_reassignment_len() {
        let source = r#"
fn stable_mut(flag i64) i64 {
    mut s = "hello"
    if flag == 1 {
        s = "world!"
        0
    } else {
        0
    }
    let n = str_len(s)
    mut i = 0
    mut sum = 0
    while i < n {
        sum = sum + str_byte_at(s, i)
        i = i + 1
    }
    sum
}
fn refreshed(idx i64) i64 {
    mut s = "hello"
    let old = str_len(s)
    s = "hi"
    let fresh = str_len(s)
    old + fresh + str_byte_at(s, idx)
}
fn main() i64 { stable_mut(arg(0)) + refreshed(arg(1)) }
"#;
        assert_eq!(analyze(source, "stable_mut"), 1);
        assert_eq!(analyze(source, "refreshed"), 1);
    }

    #[test]
    fn does_not_use_str_len_appearing_after_str_byte_at() {
        let source = r#"
fn reversed(s str, idx i64) i64 {
    let b = str_byte_at(s, idx)
    let n = str_len(s)
    b + n
}
fn main() i64 { reversed("abc", arg(0)) }
"#;
        assert_eq!(analyze(source, "reversed"), 0);
    }
}
